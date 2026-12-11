use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};
use rustls::crypto::default_fips_provider;
use rustls::{ClientConfig, RootCertStore};

static INITIALIZED: OnceLock<Result<(), String>> = OnceLock::new();

fn initialize() -> Result<()> {
    aws_lc_rs::try_fips_mode().map_err(|error| anyhow!("AWS-LC FIPS mode: {error:?}"))?;
    let version = aws_lc_rs::awslc_version();
    ensure!(
        version == "4.0.0",
        "expected AWS-LC FIPS 4.0.0, found {version}"
    );

    // Rustls permits only one process-wide installation. Own it before any
    // bridge client is constructed so its identity is known.
    default_fips_provider().install_default().map_err(|_| {
        anyhow!("Rustls default provider was installed before bridge initialization")
    })?;

    // ClientConfig::fips also checks protocol policy, including extended
    // master secret for TLS 1.2. Trust roots do not affect this check.
    let config = ClientConfig::builder()
        .with_root_certificates(RootCertStore::empty())
        .with_no_client_auth();
    ensure!(
        config.fips(),
        "Rustls default client configuration is outside FIPS mode"
    );
    Ok(())
}

pub(crate) fn require() -> Result<()> {
    INITIALIZED
        .get_or_init(|| initialize().map_err(|error| format!("{error:#}")))
        .as_ref()
        .copied()
        .map_err(|error| anyhow!("Rust TLS FIPS initialization failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_client_requires_tls12_extended_master_secret() {
        require().unwrap();
        require().unwrap();
        let mut config = ClientConfig::builder()
            .with_root_certificates(RootCertStore::empty())
            .with_no_client_auth();
        assert!(config.fips());
        assert!(config.require_ems);
        config.require_ems = false;
        assert!(!config.fips());
    }

    #[test]
    fn rejects_provider_installed_before_bridge() {
        // Rustls cannot reset its process-wide default between tests.
        const CHILD: &str = "MILVUS_STORAGE_TEST_PREINSTALLED_PROVIDER";
        if std::env::var_os(CHILD).is_some() {
            default_fips_provider().install_default().unwrap();
            let error = require().unwrap_err().to_string();
            assert!(
                error.contains("installed before bridge initialization"),
                "{error}"
            );
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}
