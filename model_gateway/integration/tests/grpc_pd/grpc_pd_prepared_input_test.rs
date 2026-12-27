#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use common::{
    grpc_harness::{
        grpc_router, grpc_router_config, serve_mock_worker_with, serve_mock_worker_with_bootstrap,
    },
    metrics_capture::render_after,
};
use llm_tokenizer::{
    chat_template::ChatTemplateContentFormat, traits::Tokenizer, MockTokenizer, TokenizerRegistry,
};
use mock_worker::{
    admin_ops::AdminOps,
    config::{Config, Role, SchedulerWire},
    engine::EngineParams,
};
use serde_json::{json, Value};
use smg::{
    config::{CircuitBreakerConfig, PolicyConfig, RetryConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::RouterTrait,
    tenant::TenantKey,
    workflow::Job,
};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::net::TcpListener;

use crate::common;

const MODEL: &str = "pd-prepared-input-test-model";
const OUTPUT_TOKENS: u32 = 3;
const ANSWER: [u32; OUTPUT_TOKENS as usize] = [1, 2, 6];
const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
const IMAGE_SECOND: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const CHAT_TEMPLATE: &str = "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or content['type'] == 'image_url' %}<image>{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
const REGISTRATION_BOUND: Duration = Duration::from_secs(30);

const ROLES: [(Role, &str, WorkerType); 3] = [
    (Role::Encode, "encoder", WorkerType::Encode),
    (Role::Prefill, "prefill", WorkerType::Prefill),
    (Role::Decode, "decode", WorkerType::Decode),
];

fn capability_with_endpoint(
    role: &str,
    bootstrap_port: Option<u16>,
    receive_endpoint: &str,
) -> String {
    let mut capability = json!({
        "version": 1,
        "role": role,
        "model_revision": "prepared-input-test-weights",
        "processor_contract": "prepared-input-test-processor",
        "layout_contract": "sglang_native_manifest_v1",
        "embedding_dtype": "bfloat16",
        "kv_backend": "mooncake",
        "embedding_backend": "mooncake",
        "topology_contract": "single-host-tp1",
        "tp_size": 1,
        "ready": true,
    });
    if role == "encoder" {
        capability["receive_endpoint"] = json!(receive_endpoint);
    }
    if let Some(port) = bootstrap_port {
        capability["bootstrap_host"] = json!("127.0.0.1");
        capability["bootstrap_port"] = json!(port);
    }
    capability.to_string()
}

async fn worker(role: Role, name: &str, bootstrap: Option<TcpListener>) -> u16 {
    worker_with(role, name, bootstrap, 0, "http://127.0.0.1:9000", false).await
}

async fn worker_with(
    role: Role,
    name: &str,
    bootstrap: Option<TcpListener>,
    encode_ms_per_item: u64,
    receive_endpoint: &str,
    realistic: bool,
) -> u16 {
    let bootstrap_port = bootstrap.as_ref().map(|listener| {
        listener
            .local_addr()
            .expect("the bootstrap listener's address")
            .port()
    });
    let configure = |port| Config {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Sglang,
        role: Some(role),
        bootstrap_base_port: bootstrap_port,
        model_id: MODEL.to_string(),
        tokenizer_path: MODEL.to_string(),
        gen_delay: Duration::ZERO,
        encode_ms_per_item,
        output_tokens: OUTPUT_TOKENS,
        engine: EngineParams {
            output_prefix: ANSWER.to_vec(),
            ..EngineParams::default()
        },
        realistic,
        supports_vision: Some(true),
        ..Config::default()
    };
    let port = match bootstrap {
        Some(bootstrap) => serve_mock_worker_with_bootstrap(bootstrap, configure).await,
        None => serve_mock_worker_with(configure).await,
    };
    let mut info = serde_json::Map::new();
    info.insert(
        "sglang_prepared".to_owned(),
        Value::String(capability_with_endpoint(
            name,
            bootstrap_port,
            receive_endpoint,
        )),
    );
    if role == Role::Encode {
        info.insert("mm_processor".to_owned(), json!("smg"));
        info.insert("mm_media_ref_schemes".to_owned(), json!("http,https,data"));
    } else {
        info.insert(
            "sglang_prepared_key".to_owned(),
            json!("prepared-input-test-contract"),
        );
    }
    mock_worker::overrides::for_port(port).patch_info(&info);
    port
}

/// The record outlives its worker, so a port the system hands out again starts from what another
/// test's finished worker left under it.
fn counted(port: u16) -> [u64; 2] {
    AdminOps::find(&format!("grpc:{port}")).map_or([0, 0], |ops| {
        let status = ops.status();
        ["requests", "encodes"].map(|count| status[count].as_u64().expect("a count"))
    })
}

fn counted_since(ports: [u16; 3], before: [[u64; 2]; 3]) -> [[u64; 2]; 3] {
    let mut counts = ports.map(counted);
    for (count, start) in counts
        .iter_mut()
        .flatten()
        .zip(before.into_iter().flatten())
    {
        *count -= start;
    }
    counts
}

async fn chat(router: &dyn RouterTrait, content: Value) -> (http::StatusCode, Value) {
    chat_naming(router, content, None).await
}

async fn chat_naming(
    router: &dyn RouterTrait,
    content: Value,
    adapter: Option<&str>,
) -> (http::StatusCode, Value) {
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let mut request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "stream": false,
    });
    if let Some(adapter) = adapter {
        request["lora_path"] = json!(adapter);
    }
    let request = serde_json::from_value(request).expect("a chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the response body");
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

async fn streamed_chat(router: &dyn RouterTrait, content: Value) -> (http::StatusCode, String) {
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let request = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "stream": true,
        "stream_options": {"include_usage": true},
    }))
    .expect("a chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the response body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("a UTF-8 body"),
    )
}

#[tokio::test]
async fn an_image_turn_takes_the_prepared_input_road_and_a_text_turn_the_pair_alone() {
    // The bootstrap port is bound ahead of every worker and handed over still bound: a number read
    // from a released listener could go to another worker's own port.
    let bootstrap_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the bootstrap port");
    let bootstrap = bootstrap_listener
        .local_addr()
        .expect("the bootstrap listener's address")
        .port();
    let mut bootstrap_listener = Some(bootstrap_listener);
    let mut ports = [0_u16; 3];
    for (port, (role, name, _)) in ports.iter_mut().zip(ROLES) {
        let handed = if role == Role::Prefill {
            bootstrap_listener.take()
        } else {
            None
        };
        *port = worker(role, name, handed).await;
    }
    let [encode, prefill, decode] = ports;
    // A port the system hands out again may carry counts from another test's finished worker; one
    // encode is recorded under the encode port to model that.
    AdminOps::register(&format!("grpc:{encode}")).record_encode();
    let before = ports.map(counted);
    let url = |port: u16| format!("grpc://127.0.0.1:{port}");

    let config = grpc_router_config()
        .mode(RoutingMode::EncodePrefillDecode {
            encode_urls: vec![(url(encode), None)],
            prefill_urls: vec![(url(prefill), Some(bootstrap))],
            decode_urls: vec![url(decode)],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        })
        .round_robin_policy()
        .startup_worker_runtime_type(Some(RuntimeType::Sglang))
        .worker_startup_timeout_secs(60)
        .worker_startup_check_interval_secs(1)
        .build_unchecked();
    let source = tempfile::tempdir().expect("a directory for the model's configuration");
    std::fs::write(source.path().join("config.json"), "{}")
        .expect("write the model's configuration");
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_content_format(ChatTemplateContentFormat::OpenAI)
            .with_chat_template(CHAT_TEMPLATE)
            .expect("the chat template"),
    );
    tokenizers
        .load(
            "prepared-input-test-tokenizer",
            MODEL,
            &source.path().to_string_lossy(),
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load the mock tokenizer");
    let mut context_config = config.clone();
    context_config.health_check.disable_health_check = true;
    let app_context =
        common::create_test_context_with_tokenizer_registry(context_config, tokenizers).await;
    app_context
        .worker_job_queue
        .get()
        .expect("the job queue")
        .submit(Job::InitializeWorkersFromConfig {
            router_config: Box::new(config),
        })
        .await
        .expect("submit the startup registration");
    let registry = app_context.worker_registry.clone();
    let started = Instant::now();
    while registry
        .get_all()
        .iter()
        .filter(|worker| worker.is_healthy())
        .count()
        < ROLES.len()
    {
        assert!(
            started.elapsed() < REGISTRATION_BOUND,
            "the three workers did not register within {REGISTRATION_BOUND:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let registered = registry.get_all();
    for (port, (_, name, worker_type)) in ports.into_iter().zip(ROLES) {
        let worker = registered
            .iter()
            .find(|worker| worker.url() == url(port))
            .expect("the worker registered under its URL");
        assert_eq!(worker.worker_type(), &worker_type, "{name}");
        let reported: Value = worker
            .metadata()
            .spec
            .labels
            .get("sglang_prepared")
            .and_then(|capability| serde_json::from_str(capability).ok())
            .expect("the worker carries the capability its server info reports");
        assert_eq!(reported["role"], name, "{reported}");
    }
    let router = grpc_router(&app_context, Vec::new()).await;

    let (status, body) = chat(router.as_ref(), json!("Say hello.")).await;
    assert_eq!(status, http::StatusCode::OK, "a text turn: {body}");
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a text turn: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 0], [1, 0], [1, 0]],
        "a text turn is one request of the prefill and of the decode worker and asks nothing \
         of the encode worker"
    );

    let (status, body) = chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(status, http::StatusCode::OK, "a turn with an image: {body}");
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a turn with an image: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 1], [2, 0], [2, 0]],
        "the image is one encode request of the encode worker, and the turn one more request \
         of the prefill and of the decode worker"
    );
    let image_turn = body.clone();

    let (status, body) = chat_naming(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
        Some("adapter"),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::BAD_REQUEST,
        "a turn with an image and a LoRA adapter: {body}"
    );
    assert_eq!(
        body["error"]["code"], "sglang_epd_capability",
        "a turn with an image and a LoRA adapter: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 1], [2, 0], [2, 0]],
        "a prepared request holds no LoRA adapter: the turn is refused before the encode, the \
         prefill or the decode worker is asked"
    );

    let (status, body) = chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in these pictures?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "a turn with two images: {body}"
    );
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a turn with two images: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 2], [3, 0], [3, 0]],
        "the two images are one encode request of the one encode worker, and the turn one more \
         request of the prefill and of the decode worker"
    );

    let (status, stream) = streamed_chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "a streamed turn with an image: {stream}"
    );
    let events: Vec<&str> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    let (end, events) = events.split_last().expect("a streamed event");
    assert_eq!(
        *end, "[DONE]",
        "a streamed turn with an image ends on its marker: {stream}"
    );
    let chunks: Vec<Value> = events
        .iter()
        .map(|event| serde_json::from_str(event).expect("a chunk"))
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        text, image_turn["choices"][0]["message"]["content"],
        "the streamed deltas join to the text of the turn with an image: {stream}"
    );
    let finishes: Vec<&Value> = chunks
        .iter()
        .map(|chunk| &chunk["choices"][0]["finish_reason"])
        .filter(|reason| !reason.is_null())
        .collect();
    assert_eq!(
        finishes,
        [&image_turn["choices"][0]["finish_reason"]],
        "one chunk finishes as the turn with an image did: {stream}"
    );
    let usage = chunks.last().map(|chunk| &chunk["usage"]);
    assert_eq!(
        usage.map(|usage| [&usage["prompt_tokens"], &usage["completion_tokens"]]),
        Some([&image_turn["usage"]["prompt_tokens"], &json!(OUTPUT_TOKENS)]),
        "the usage chunk counts the prompt of the turn with an image and the decode worker's \
         tokens: {stream}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 3], [4, 0], [4, 0]],
        "the streamed image is one more encode request of the encode worker, and the turn one \
         more request of the prefill and of the decode worker"
    );

    // An encoder outage leaves the same router serving text on PD. A
    // media turn must fail until the original encoder comes back.
    let encoder = registry.get_by_url(&url(encode)).unwrap();
    use smg::server::health::ProbeState;
    let probe = ProbeState::new(app_context.inflight_tracker.clone());
    let image = json!([{"type": "image_url", "image_url": {"url": IMAGE}}]);
    for healthy in [false, true] {
        use smg_worker::worker::WorkerStatus;
        encoder.set_status(if healthy {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        });
        probe.recompute(
            &registry,
            &app_context.tokenizer_registry,
            &app_context.router_config,
        );
        assert_eq!(probe.readiness_response().status(), http::StatusCode::OK);
        assert_eq!(probe.readiness().text_only, !healthy);
        let (status, body) = chat(router.as_ref(), json!("Say hello.")).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        assert_eq!(body["usage"]["completion_tokens"], OUTPUT_TOKENS);
        let (status, body) = chat(router.as_ref(), image.clone()).await;
        let expected = if healthy {
            http::StatusCode::OK
        } else {
            http::StatusCode::SERVICE_UNAVAILABLE
        };
        assert_eq!(status, expected, "{body}");
    }
}

struct PreparedRetryCluster {
    router: Box<dyn RouterTrait>,
    http: reqwest::Client,
    admin_port: u16,
    admin_task: tokio::task::JoinHandle<()>,
    _model_dir: tempfile::TempDir,
}

impl PreparedRetryCluster {
    async fn boot(
        encode_ports: &[u16],
        prefill: u16,
        bootstrap: u16,
        decode: u16,
        tok_id: &str,
    ) -> Self {
        let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("admin port");
        let admin_port = admin_listener.local_addr().expect("admin addr").port();
        #[expect(
            clippy::disallowed_methods,
            reason = "ephemeral mock admin server aborted on drop"
        )]
        let admin_task = tokio::spawn(mock_worker::admin::serve_with_listener(
            Arc::new(Config::default()),
            admin_listener,
        ));
        let url = |p: u16| format!("grpc://127.0.0.1:{p}");
        let config = grpc_router_config()
            .mode(RoutingMode::EncodePrefillDecode {
                encode_urls: encode_ports.iter().map(|&p| (url(p), None)).collect(),
                prefill_urls: vec![(url(prefill), Some(bootstrap))],
                decode_urls: vec![url(decode)],
                encode_policy: Some(PolicyConfig::ConsistentHashing),
                prefill_policy: None,
                decode_policy: None,
            })
            .round_robin_policy()
            .retry_config(RetryConfig {
                max_retries: 3,
                initial_backoff_ms: 5,
                max_backoff_ms: 10,
                ..RetryConfig::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 10,
                ..CircuitBreakerConfig::default()
            })
            .startup_worker_runtime_type(Some(RuntimeType::Sglang))
            .worker_startup_timeout_secs(60)
            .worker_startup_check_interval_secs(1)
            .build_unchecked();
        let source = tempfile::tempdir().expect("temp model dir");
        std::fs::write(source.path().join("config.json"), "{}").expect("write config.json");
        let tokenizers = Arc::new(TokenizerRegistry::new());
        let tok: Arc<dyn Tokenizer> = Arc::new(
            MockTokenizer::new()
                .with_content_format(ChatTemplateContentFormat::OpenAI)
                .with_chat_template(CHAT_TEMPLATE)
                .expect("chat template"),
        );
        tokenizers
            .load(
                tok_id,
                MODEL,
                &source.path().to_string_lossy(),
                || async move { Ok(tok) },
            )
            .await
            .expect("load tokenizer");
        let mut ctx_cfg = config.clone();
        ctx_cfg.health_check.disable_health_check = true;
        let app_ctx =
            common::create_test_context_with_tokenizer_registry(ctx_cfg, tokenizers).await;
        app_ctx
            .worker_job_queue
            .get()
            .expect("job queue")
            .submit(Job::InitializeWorkersFromConfig {
                router_config: Box::new(config),
            })
            .await
            .expect("submit startup registration");
        let expected = encode_ports.len() + 2;
        let started = Instant::now();
        while app_ctx
            .worker_registry
            .get_all()
            .iter()
            .filter(|w| w.is_healthy())
            .count()
            < expected
        {
            assert!(
                started.elapsed() < REGISTRATION_BOUND,
                "workers did not register"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Self {
            router: grpc_router(&app_ctx, Vec::new()).await,
            http: app_ctx.client.clone(),
            admin_port,
            admin_task,
            _model_dir: source,
        }
    }

    async fn arm_fault(&self, port: u16, query: &str) {
        let url = format!(
            "http://127.0.0.1:{}/admin/fault/grpc:{port}/fail?{query}",
            self.admin_port
        );
        assert_eq!(
            self.http
                .post(url)
                .send()
                .await
                .expect("arm fault")
                .status(),
            reqwest::StatusCode::OK
        );
    }

    async fn fail_pending(&self, port: u16) -> Option<u64> {
        let url = format!(
            "http://127.0.0.1:{}/admin/fault/grpc:{port}",
            self.admin_port
        );
        let resp = self.http.get(url).send().await.expect("read fault");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        resp.json::<Value>().await.expect("fault json")["workers"][0]["fail_pending"].as_u64()
    }
}

impl Drop for PreparedRetryCluster {
    fn drop(&mut self) {
        self.admin_task.abort();
    }
}

#[test]
fn prepared_input_retries_onto_healthy_encoder_and_stops_on_client_or_pd_failures() {
    let mut prefill_url = String::new();
    let mut decode_url = String::new();
    let one_image = || {
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ])
    };
    let two_images = || {
        json!([
            {"type": "text", "text": "Compare these two pictures."},
            {"type": "image_url", "image_url": {"url": IMAGE}},
            {"type": "image_url", "image_url": {"url": IMAGE_SECOND}},
        ])
    };

    let rendered = render_after(|| async {
        let bl = TcpListener::bind("127.0.0.1:0").await.expect("bootstrap");
        let bootstrap = bl.local_addr().expect("addr").port();
        let e1 = worker_with(
            Role::Encode,
            "encoder",
            None,
            0,
            "http://127.0.0.1:9001",
            true,
        )
        .await;
        let e2 = worker_with(
            Role::Encode,
            "encoder",
            None,
            0,
            "http://127.0.0.1:9002",
            true,
        )
        .await;
        let prefill = worker_with(
            Role::Prefill,
            "prefill",
            Some(bl),
            150,
            "http://127.0.0.1:9000",
            false,
        )
        .await;
        let decode = worker_with(
            Role::Decode,
            "decode",
            None,
            0,
            "http://127.0.0.1:9000",
            false,
        )
        .await;
        prefill_url = format!("grpc://127.0.0.1:{prefill}");
        decode_url = format!("grpc://127.0.0.1:{decode}");
        let cluster =
            PreparedRetryCluster::boot(&[e1, e2], prefill, bootstrap, decode, "retry-tok-1").await;

        let (e1_before, e2_before) = (counted(e1)[1], counted(e2)[1]);
        let (status, body) = chat(cluster.router.as_ref(), one_image()).await;
        assert_eq!(status, http::StatusCode::OK, "warm-up failed: {body}");
        let (primary, backup) = if counted(e1)[1] > e1_before {
            (e1, e2)
        } else {
            assert!(counted(e2)[1] > e2_before);
            (e2, e1)
        };

        // 1. UNAVAILABLE (503) and CANCELLED (499) retry transparently onto backup.
        for (code, label) in [(503_u16, "UNAVAILABLE"), (499_u16, "CANCELLED")] {
            cluster
                .arm_fault(primary, &format!("status={code}&count=10"))
                .await;
            let backup_before = counted(backup)[1];
            let (status, body) = chat(cluster.router.as_ref(), one_image()).await;
            assert_eq!(status, http::StatusCode::OK, "{label} retry failed: {body}");
            assert_eq!(body["usage"]["completion_tokens"], OUTPUT_TOKENS);
            assert_eq!(cluster.fail_pending(primary).await, Some(9));
            assert_eq!(counted(backup)[1], backup_before + 1);
        }

        // 2. 2-image RESOURCE_EXHAUSTED (429) collapses retry onto backup.
        cluster.arm_fault(primary, "status=429").await;
        let backup_before = counted(backup)[1];
        let (status, body) = chat(cluster.router.as_ref(), two_images()).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "2-image 429 retry failed: {body}"
        );
        assert_eq!(body["usage"]["completion_tokens"], OUTPUT_TOKENS);
        assert!(counted(backup)[1] > backup_before);

        // 3. Client INVALID_ARGUMENT (400) stops immediately without touching backup.
        cluster.arm_fault(primary, "status=400&count=10").await;
        let backup_before = counted(backup)[1];
        let (status, body) = chat(cluster.router.as_ref(), one_image()).await;
        assert_eq!(
            status,
            http::StatusCode::BAD_REQUEST,
            "400 must not retry: {body}"
        );
        assert_eq!(cluster.fail_pending(primary).await, Some(9));
        assert_eq!(counted(backup)[1], backup_before);
        cluster.arm_fault(primary, "status=0").await;
    });

    for (role, worker_url) in [("prefill", &prefill_url), ("decode", &decode_url)] {
        let has_cb_failure = rendered.lines().any(|line| {
            line.starts_with("smg_worker_cb_outcomes_total{")
                && line.contains(worker_url.as_str())
                && line.contains("outcome=\"failure\"")
        });
        assert!(!has_cb_failure, "{role} recorded CB failure:\n{rendered}");
    }

    // 4. Prefill 503 and mid-stream decode failure (503 after_tokens=1) never replay PreparedInput.
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async {
        let bl = TcpListener::bind("127.0.0.1:0").await.expect("bootstrap");
        let bootstrap = bl.local_addr().expect("addr").port();
        let e1 = worker_with(
            Role::Encode,
            "encoder",
            None,
            0,
            "http://127.0.0.1:9001",
            true,
        )
        .await;
        let prefill = worker_with(
            Role::Prefill,
            "prefill",
            Some(bl),
            0,
            "http://127.0.0.1:9000",
            true,
        )
        .await;
        let decode = worker_with(
            Role::Decode,
            "decode",
            None,
            0,
            "http://127.0.0.1:9000",
            true,
        )
        .await;
        let cluster =
            PreparedRetryCluster::boot(&[e1], prefill, bootstrap, decode, "retry-tok-2").await;

        cluster.arm_fault(prefill, "status=503&count=10").await;
        let (status, body) = chat(cluster.router.as_ref(), one_image()).await;
        assert_eq!(status, http::StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(cluster.fail_pending(prefill).await, Some(9));
        cluster.arm_fault(prefill, "status=0").await;

        cluster
            .arm_fault(decode, "status=503&after_tokens=1&count=10")
            .await;
        let (status, body) = chat(cluster.router.as_ref(), one_image()).await;
        assert_ne!(status, http::StatusCode::OK, "{body}");
        assert_eq!(cluster.fail_pending(decode).await, Some(9));
        cluster.arm_fault(decode, "status=0").await;
    });
}
