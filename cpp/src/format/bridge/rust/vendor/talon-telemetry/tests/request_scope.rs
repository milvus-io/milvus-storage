#![cfg(feature = "recording")]

use talon_telemetry::{Config, Mode, Operation, TraceContext, TraceParent};

#[tokio::test]
async fn embedded_telemetry_requires_admission_on_each_poll() {
    talon_telemetry::configure(Config {
        mode: Mode::RequestScoped,
        v2_endpoints: vec!["127.0.0.1:1".into()],
        ..Default::default()
    })
    .unwrap();
    let parent = TraceContext::from_w3c(
        "00-11111111111111111111111111111111-2222222222222222-01",
        Some("vendor=value"),
    )
    .unwrap();
    let request = Operation::request(Some(parent.clone()), false);
    let no_parent = Operation::request(None, true);
    let outside_request = async {
        for _ in 0..3 {
            assert!(!talon_telemetry::enabled());
            assert!(!talon_telemetry::v2_enabled("127.0.0.1:1"));
            for source in [TraceParent::Explicit(&parent), TraceParent::Root] {
                assert!(Operation::new("detached", "client", source).carrier().is_none());
            }
            tokio::task::yield_now().await;
        }
    };
    let admitted = request.scope(async {
        for _ in 0..3 {
            assert!(talon_telemetry::v2_enabled("127.0.0.1:1"));
            assert!(!talon_telemetry::v2_enabled("127.0.0.1:2"));
            let rpc = Operation::new("rpc", "client", TraceParent::Inherit);
            assert_eq!(rpc.carrier(), Some(&parent));
            assert!(!rpc.is_recording());
            assert!(Operation::new("root", "client", TraceParent::Root).carrier().is_none());
            no_parent.in_scope(|| assert!(!talon_telemetry::enabled()));
            tokio::task::yield_now().await;
        }
    });
    tokio::join!(admitted, outside_request);
    assert!(!talon_telemetry::enabled());
}
