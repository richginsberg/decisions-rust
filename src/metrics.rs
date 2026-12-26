//! `/metrics`: Prometheus text exposition, mirroring vLLM's where a line item applies to a decision server.
//!
//! Three groups (the README's "Metrics" section documents each line):
//!
//! - `vllm:*`: carried over from vLLM's OpenAI server with its names, types, help strings and labels
//!   (`model_name`, `engine`), so dashboards and autoscalers written for vLLM read this server unchanged. Only
//!   the items that mean something here are kept: there is no generation, so nothing about output tokens, time
//!   to first token, the KV cache or sampling parameters.
//! - `http_*`: the request counters and durations vLLM's server adds through prometheus-fastapi-instrumentator.
//! - `decision:*`: this server's own, for what vLLM has no item for: questions, sequences, forward passes,
//!   Locate, and the batcher's backpressure.
//!
//! Counters and histograms are lock-free atomics updated on the request and GPU threads; gauges that describe
//! the moment (queue depth, throughput) are read when the page is rendered.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;

/// vLLM's `request_latency` bucket family (0.3 s to 7680 s), preceded by finer boundaries: a decision takes
/// 20 to 500 ms, all of which would fall in vLLM's first bucket. Every boundary vLLM emits is still emitted.
pub const LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
    240.0, 480.0, 960.0, 1920.0, 7680.0,
];
/// vLLM's `request_tokens` family: a 1-2-5 series up to the model's length limit.
pub const TOKEN_BUCKETS: &[f64] = &[1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0, 50000.0];
/// Sequences in one forward pass.
pub const SEQUENCE_BUCKETS: &[f64] = &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
/// vLLM's `iteration_tokens` family, which is what a pass's token count corresponds to.
pub const PASS_TOKEN_BUCKETS: &[f64] = &[1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0];
/// Forward passes take 20 ms to about a second.
pub const PASS_SECONDS_BUCKETS: &[f64] = &[0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0];
/// The instrumentator's handler-level duration buckets (0.1, 0.5, 1), with finer ones before and between.
pub const HTTP_BUCKETS: &[f64] = &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

#[derive(Default)]
pub struct Counter(AtomicU64);

impl Counter {
    pub fn add(&self, value: u64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }
    pub fn inc(&self) {
        self.add(1);
    }
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Default)]
pub struct Gauge(AtomicI64);

impl Gauge {
    pub fn add(&self, value: i64) {
        self.0.fetch_add(value, Ordering::Relaxed);
    }
    pub fn get(&self) -> i64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// A counter per label value (a small, mostly fixed set), keyed by the value.
#[derive(Default)]
pub struct CounterBy(Mutex<BTreeMap<String, u64>>);

impl CounterBy {
    /// With these values present from the start at 0, so a rate over them never misses the first event.
    pub fn with(values: &[&str]) -> Self {
        Self(Mutex::new(values.iter().map(|v| (v.to_string(), 0)).collect()))
    }
    pub fn add(&self, value: &str, by: u64) {
        *self.0.lock().entry(value.to_string()).or_insert(0) += by;
    }
    pub fn inc(&self, value: &str) {
        self.add(value, 1);
    }
    pub fn get(&self, value: &str) -> u64 {
        self.0.lock().get(value).copied().unwrap_or(0)
    }
    fn snapshot(&self) -> Vec<(String, u64)> {
        self.0.lock().iter().map(|(k, v)| (k.clone(), *v)).collect()
    }
}

pub struct Histogram {
    bounds: &'static [f64],
    /// Observations at or under each bound (not cumulative; summed when rendered), then those above the last.
    buckets: Vec<AtomicU64>,
    /// The sum of observations, as f64 bits.
    sum: AtomicU64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        Self { bounds, buckets: (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect(), sum: AtomicU64::new(0f64.to_bits()) }
    }
    pub fn observe(&self, value: f64) {
        let index = self.bounds.iter().position(|&bound| value <= bound).unwrap_or(self.bounds.len());
        self.buckets[index].fetch_add(1, Ordering::Relaxed);
        let mut bits = self.sum.load(Ordering::Relaxed);
        while let Err(current) = self.sum.compare_exchange_weak(bits, (f64::from_bits(bits) + value).to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
            bits = current;
        }
    }
    pub fn count(&self) -> u64 {
        self.buckets.iter().map(|b| b.load(Ordering::Relaxed)).sum()
    }
    pub fn sum(&self) -> f64 {
        f64::from_bits(self.sum.load(Ordering::Relaxed))
    }
}

/// One histogram per label value of a fixed set.
pub struct HistogramBy(Vec<(&'static str, Histogram)>);

impl HistogramBy {
    pub fn new(values: &[&'static str], bounds: &'static [f64]) -> Self {
        Self(values.iter().map(|&v| (v, Histogram::new(bounds))).collect())
    }
    /// A value outside the set is dropped (the sets are closed: pass kinds, HTTP handlers).
    pub fn observe(&self, value: &str, observation: f64) {
        if let Some((_, histogram)) = self.0.iter().find(|(v, _)| *v == value) {
            histogram.observe(observation);
        }
    }
    pub fn get(&self, value: &str) -> Option<&Histogram> {
        self.0.iter().find(|(v, _)| *v == value).map(|(_, h)| h)
    }
}

/// The kinds of forward pass.
pub const PASS_KINDS: [&str; 2] = ["decision", "locate"];
/// The routes, as the `handler` label; anything else is "none", as the instrumentator labels unmatched paths.
pub const HANDLERS: [&str; 7] = ["/", "/health", "/metrics", "/v1/models", "/v1/decisions", "/v1/systemone", "none"];

pub fn handler_of(path: &str) -> &'static str {
    HANDLERS.iter().copied().find(|&h| h == path).unwrap_or("none")
}

pub struct Metrics {
    started: f64,

    // ---- carried over from vLLM
    /// Requests with at least one sequence run or running, not yet answered.
    pub requests_running: Gauge,
    /// Requests admitted and still waiting for their first forward pass.
    pub requests_waiting: Gauge,
    /// Tokens of the sequences run through the model (text, template and image positions).
    pub prompt_tokens: Counter,
    /// Finished requests by `finished_reason`: stop (answered), abort (the client went away first), error (a
    /// forward pass failed with a server error).
    pub request_success: CounterBy,
    /// Requests refused at admission because the queue was full (HTTP 529), by `reason`.
    pub admission_rejections: CounterBy,
    pub request_prompt_tokens: Histogram,
    pub e2e_request_latency: Histogram,
    pub request_queue_time: Histogram,
    pub request_inference_time: Histogram,

    // ---- HTTP, as prometheus-fastapi-instrumentator
    /// Keyed `handler|method|status class`.
    pub http_requests: CounterBy,
    pub http_request_duration: HistogramBy,

    // ---- this server's own
    pub questions: CounterBy,
    pub sequences: CounterBy,
    pub passes: CounterBy,
    pub pass_failures: CounterBy,
    pub pass_tokens: HistogramBy,
    pub pass_sequences: HistogramBy,
    pub pass_duration: HistogramBy,
    pub request_failures: CounterBy,
    pub request_images: Counter,
    pub locate_spans: Counter,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            started: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
            requests_running: Gauge::default(),
            requests_waiting: Gauge::default(),
            prompt_tokens: Counter::default(),
            request_success: CounterBy::with(&["stop", "abort", "error"]),
            admission_rejections: CounterBy::with(&["max_num_queued_tokens"]),
            request_prompt_tokens: Histogram::new(TOKEN_BUCKETS),
            e2e_request_latency: Histogram::new(LATENCY_BUCKETS),
            request_queue_time: Histogram::new(LATENCY_BUCKETS),
            request_inference_time: Histogram::new(LATENCY_BUCKETS),
            http_requests: CounterBy::default(),
            http_request_duration: HistogramBy::new(&HANDLERS, HTTP_BUCKETS),
            questions: CounterBy::with(&["choice", "score", "noul", "locate"]),
            sequences: CounterBy::with(&PASS_KINDS),
            passes: CounterBy::with(&PASS_KINDS),
            pass_failures: CounterBy::with(&PASS_KINDS),
            pass_tokens: HistogramBy::new(&PASS_KINDS, PASS_TOKEN_BUCKETS),
            pass_sequences: HistogramBy::new(&PASS_KINDS, SEQUENCE_BUCKETS),
            pass_duration: HistogramBy::new(&PASS_KINDS, PASS_SECONDS_BUCKETS),
            request_failures: CounterBy::default(),
            request_images: Counter::default(),
            locate_spans: Counter::default(),
        }
    }

    /// One HTTP response: `status` as its class ("2xx"), as the instrumentator groups them.
    pub fn http(&self, path: &str, method: &str, status: u16, seconds: f64) {
        let handler = handler_of(path);
        self.http_requests.inc(&format!("{handler}|{method}|{}xx", status / 100));
        self.http_request_duration.observe(handler, seconds);
    }
}

/// What the page shows that is read at render time rather than counted.
pub struct Live {
    pub model_name: String,
    /// The batcher's backpressure estimate: tokens admitted and not yet answered.
    pub queued_tokens: usize,
    /// Tokens per second over recent forward passes (none before the first).
    pub tokens_per_second: Option<f64>,
    /// `decision:info` labels beyond the model's name, in order.
    pub info: Vec<(&'static str, String)>,
}

fn escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn number(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e15 { format!("{value:.1}") } else { format!("{value}") }
}

struct Page {
    out: String,
}

impl Page {
    fn head(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    }
    fn sample(&mut self, name: &str, labels: &str, value: f64) {
        let _ = writeln!(self.out, "{name}{{{labels}}} {}", number(value));
    }
    fn histogram(&mut self, name: &str, labels: &str, histogram: &Histogram) {
        let mut cumulative = 0u64;
        for (bound, bucket) in histogram.bounds.iter().zip(&histogram.buckets) {
            cumulative += bucket.load(Ordering::Relaxed);
            let _ = writeln!(self.out, "{name}_bucket{{le=\"{}\",{labels}}} {}", number(*bound), number(cumulative as f64));
        }
        let total = histogram.count();
        let _ = writeln!(self.out, "{name}_bucket{{le=\"+Inf\",{labels}}} {}", number(total as f64));
        let _ = writeln!(self.out, "{name}_count{{{labels}}} {}", number(total as f64));
        let _ = writeln!(self.out, "{name}_sum{{{labels}}} {}", histogram.sum());
    }
}

impl Metrics {
    /// The page, in Prometheus text format 0.0.4.
    pub fn render(&self, live: &Live) -> String {
        let model = format!("model_name=\"{}\"", escape(&live.model_name));
        // vLLM labels every engine metric with the model and the engine's index; there is one engine here.
        let engine = format!("engine=\"0\",{model}");
        let mut page = Page { out: String::with_capacity(16 << 10) };

        page.head("vllm:num_requests_running", "gauge", "Number of requests in model execution batches.");
        page.sample("vllm:num_requests_running", &engine, self.requests_running.get().max(0) as f64);
        page.head("vllm:num_requests_waiting", "gauge", "Number of requests waiting to be processed.");
        page.sample("vllm:num_requests_waiting", &engine, self.requests_waiting.get().max(0) as f64);
        page.head("vllm:prompt_tokens_total", "counter", "Number of prefill tokens processed.");
        page.sample("vllm:prompt_tokens_total", &engine, self.prompt_tokens.get() as f64);
        page.head("vllm:request_success_total", "counter", "Count of successfully processed requests.");
        for (reason, count) in self.request_success.snapshot() {
            page.sample("vllm:request_success_total", &format!("{engine},finished_reason=\"{reason}\""), count as f64);
        }
        page.head("vllm:admission_rejections_total", "counter", "Number of admission attempts rejected by a queue limit, by reason.");
        for (reason, count) in self.admission_rejections.snapshot() {
            page.sample("vllm:admission_rejections_total", &format!("{model},reason=\"{reason}\""), count as f64);
        }
        page.head("vllm:request_prompt_tokens", "histogram", "Number of prefill tokens processed.");
        page.histogram("vllm:request_prompt_tokens", &engine, &self.request_prompt_tokens);
        page.head("vllm:e2e_request_latency_seconds", "histogram", "Histogram of e2e request latency in seconds.");
        page.histogram("vllm:e2e_request_latency_seconds", &engine, &self.e2e_request_latency);
        page.head("vllm:request_queue_time_seconds", "histogram", "Histogram of time spent in WAITING phase for request.");
        page.histogram("vllm:request_queue_time_seconds", &engine, &self.request_queue_time);
        page.head("vllm:request_inference_time_seconds", "histogram", "Histogram of time spent in RUNNING phase for request.");
        page.histogram("vllm:request_inference_time_seconds", &engine, &self.request_inference_time);

        page.head("http_requests_total", "counter", "Total number of requests by method, status and handler.");
        for (key, count) in self.http_requests.snapshot() {
            let mut parts = key.split('|');
            let (handler, method, status) = (parts.next().unwrap_or("none"), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
            page.sample("http_requests_total", &format!("handler=\"{handler}\",method=\"{method}\",status=\"{status}\""), count as f64);
        }
        page.head("http_request_duration_seconds", "histogram", "Duration of HTTP requests in seconds, by handler.");
        for (handler, histogram) in &self.http_request_duration.0 {
            if histogram.count() > 0 {
                page.histogram("http_request_duration_seconds", &format!("handler=\"{handler}\""), histogram);
            }
        }

        page.head("decision:questions_total", "counter", "Questions answered, by question type.");
        for (kind, count) in self.questions.snapshot() {
            page.sample("decision:questions_total", &format!("{model},type=\"{kind}\""), count as f64);
        }
        page.head("decision:sequences_total", "counter", "Token sequences run through the model, by kind of forward pass.");
        for (kind, count) in self.sequences.snapshot() {
            page.sample("decision:sequences_total", &format!("{model},kind=\"{kind}\""), count as f64);
        }
        page.head("decision:passes_total", "counter", "Forward passes completed, by kind.");
        for (kind, count) in self.passes.snapshot() {
            page.sample("decision:passes_total", &format!("{model},kind=\"{kind}\""), count as f64);
        }
        page.head("decision:pass_failures_total", "counter", "Forward passes that returned an error, by kind.");
        for (kind, count) in self.pass_failures.snapshot() {
            page.sample("decision:pass_failures_total", &format!("{model},kind=\"{kind}\""), count as f64);
        }
        for (name, help, family) in [
            ("decision:pass_tokens", "Tokens in a forward pass (the sum of its sequences).", &self.pass_tokens),
            ("decision:pass_sequences", "Sequences batched into a forward pass.", &self.pass_sequences),
            ("decision:pass_duration_seconds", "Wall time of a forward pass, in seconds.", &self.pass_duration),
        ] {
            page.head(name, "histogram", help);
            for (kind, histogram) in &family.0 {
                page.histogram(name, &format!("{model},kind=\"{kind}\""), histogram);
            }
        }
        page.head("decision:request_failures_total", "counter", "Decision requests answered with an error, by HTTP status code.");
        for (status, count) in self.request_failures.snapshot() {
            page.sample("decision:request_failures_total", &format!("{model},status=\"{status}\""), count as f64);
        }
        page.head("decision:request_images_total", "counter", "Images in answered requests.");
        page.sample("decision:request_images_total", &model, self.request_images.get() as f64);
        page.head("decision:locate_spans_total", "counter", "Spans returned for locate questions.");
        page.sample("decision:locate_spans_total", &model, self.locate_spans.get() as f64);
        page.head("decision:queued_tokens", "gauge", "Tokens of requests admitted and not yet answered (the backpressure estimate).");
        page.sample("decision:queued_tokens", &model, live.queued_tokens as f64);
        page.head("decision:throughput_tokens_per_second", "gauge", "Tokens per second over recent forward passes (a moving average; 0 before the first pass).");
        page.sample("decision:throughput_tokens_per_second", &model, live.tokens_per_second.unwrap_or(0.0));
        page.head("decision:info", "gauge", "The serving configuration, as labels; the value is always 1.");
        let mut info = model.clone();
        for (name, value) in &live.info {
            let _ = write!(info, ",{name}=\"{}\"", escape(value));
        }
        page.sample("decision:info", &info, 1.0);
        page.head("process_start_time_seconds", "gauge", "Start time of the process since unix epoch in seconds.");
        let _ = writeln!(page.out, "process_start_time_seconds {}", self.started);
        page.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live() -> Live {
        Live { model_name: "pplx-decider-v1.3".into(), queued_tokens: 120, tokens_per_second: Some(8000.0), info: vec![("protocol_version", "4".into())] }
    }

    #[test]
    fn histograms_are_cumulative_with_sum_and_count() {
        let metrics = Metrics::new();
        for seconds in [0.004, 0.04, 0.04, 0.4, 9000.0] {
            metrics.e2e_request_latency.observe(seconds);
        }
        let page = metrics.render(&live());
        let labels = "engine=\"0\",model_name=\"pplx-decider-v1.3\"";
        let line = |le: &str| format!("vllm:e2e_request_latency_seconds_bucket{{le=\"{le}\",{labels}}}");
        assert!(page.contains(&format!("{} 1.0\n", line("0.005"))));
        assert!(page.contains(&format!("{} 3.0\n", line("0.05"))));
        assert!(page.contains(&format!("{} 3.0\n", line("0.3"))), "vLLM's own first boundary is present");
        assert!(page.contains(&format!("{} 4.0\n", line("0.5"))));
        assert!(page.contains(&format!("{} 4.0\n", line("7680.0"))));
        assert!(page.contains(&format!("{} 5.0\n", line("+Inf"))));
        assert!(page.contains(&format!("vllm:e2e_request_latency_seconds_count{{{labels}}} 5.0\n")));
        assert_eq!(metrics.e2e_request_latency.sum(), 0.004 + 0.04 + 0.04 + 0.4 + 9000.0);
    }

    #[test]
    fn page_is_well_formed_exposition() {
        let metrics = Metrics::new();
        metrics.http("/v1/decisions", "POST", 200, 0.03);
        metrics.http("/nope", "GET", 404, 0.001);
        metrics.request_failures.inc("422");
        let page = metrics.render(&live());
        let mut typed = std::collections::BTreeSet::new();
        for line in page.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                assert!(typed.insert(rest.split(' ').next().unwrap().to_string()), "{line} declared twice");
            } else if !line.starts_with('#') {
                let (series, value) = line.rsplit_once(' ').expect("a sample has a value");
                value.parse::<f64>().unwrap_or_else(|_| panic!("{line}"));
                let name = series.split('{').next().unwrap();
                let family = ["_bucket", "_count", "_sum", "_total"].iter().find_map(|s| name.strip_suffix(s)).unwrap_or(name);
                assert!(typed.contains(family) || typed.contains(name), "{name} has no TYPE line");
            }
        }
        assert!(page.contains("http_requests_total{handler=\"/v1/decisions\",method=\"POST\",status=\"2xx\"} 1.0"));
        assert!(page.contains("http_requests_total{handler=\"none\",method=\"GET\",status=\"4xx\"} 1.0"));
        assert!(page.contains("vllm:request_success_total{engine=\"0\",model_name=\"pplx-decider-v1.3\",finished_reason=\"stop\"} 0.0"));
        assert!(page.contains("decision:info{model_name=\"pplx-decider-v1.3\",protocol_version=\"4\"} 1.0"));
        assert!(page.contains("decision:queued_tokens{model_name=\"pplx-decider-v1.3\"} 120.0"));
    }
}
