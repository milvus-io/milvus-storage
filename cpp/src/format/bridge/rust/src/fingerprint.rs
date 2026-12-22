// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

//! Explore fingerprints. Only immutable objects within the same verified source
//! are comparable. Encoding errors fail Explore before publication.
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Each component is length-prefixed canonical JSON. Preserve arrays (schema
/// order, file order, offsets), even when serde_json enables preserve_order.
fn component(hash: &mut Sha256, input: impl Serialize) -> serde_json::Result<()> {
    let mut value = serde_json::to_value(input)?;
    value.sort_all_objects();
    let bytes = serde_json::to_vec(&value)?;
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
    Ok(())
}

pub(crate) struct Fingerprint(Sha256);

impl Fingerprint {
    pub(crate) fn new(
        format: &str,
        source: impl Serialize,
        schema: impl Serialize,
    ) -> serde_json::Result<Self> {
        let mut hash = Sha256::new();
        component(&mut hash, ("v1", format))?;
        component(&mut hash, source)?;
        component(&mut hash, schema)?;
        Ok(Self(hash))
    }

    pub(crate) fn file(
        &self,
        data: impl Serialize,
        deletes: impl Serialize,
        rows: u64,
    ) -> serde_json::Result<String> {
        let mut hash = self.0.clone();
        component(&mut hash, data)?;
        component(&mut hash, deletes)?;
        hash.update(rows.to_be_bytes());
        Ok(format!("v1:{:x}", hash.finalize()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_unambiguous_and_source_scoped() {
        let prefix = Fingerprint::new("test", "source", ()).unwrap();
        let expected = prefix.file(["a", "bc"], (), 4).unwrap();
        assert_ne!(expected, prefix.file(["ab", "c"], (), 4).unwrap());
        assert_ne!(expected, prefix.file(["bc", "a"], (), 4).unwrap());
        assert_ne!(expected, prefix.file(["a", "bc"], (), 5).unwrap());
        assert_ne!(
            expected,
            Fingerprint::new("test", "new", ())
                .unwrap()
                .file(["a", "bc"], (), 4)
                .unwrap()
        );
    }
}
