// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

//! Lance schema and immutable fragment identity for a single Explore scan.

use arrow_schema::DataType;
use lance_core::{Error as LanceError, Result};
use lance_table::format::{Fragment, Manifest, RowIdMeta};

use crate::fingerprint::Fingerprint;

fn lance_field(field: &lance_core::datatypes::Field, legacy: bool) -> Result<serde_json::Value> {
    // Legacy dictionary indices refer to ordered values in the manifest.
    let dictionary = if legacy && matches!(field.data_type(), DataType::Dictionary(_, _)) {
        use arrow::row::{RowConverter, SortField};
        use sha2::{Digest, Sha256};
        let values = field
            .dictionary
            .as_ref()
            .and_then(|d| d.values.as_ref())
            .ok_or_else(|| {
                LanceError::invalid_input(format!("Missing dictionary values for {}", field.name))
            })?;
        let converter = RowConverter::new(vec![SortField::new(values.data_type().clone())])?;
        let rows = converter.convert_columns(std::slice::from_ref(values))?;
        let mut digest = Sha256::new();
        for row in &rows {
            let bytes = row.as_ref();
            digest.update((bytes.len() as u64).to_be_bytes());
            digest.update(bytes);
        }
        Some(format!("{:x}", digest.finalize()))
    } else {
        None
    };
    Ok(serde_json::json!([
        field.id,
        field.parent_id,
        field.name,
        field.logical_type.to_string(),
        field.nullable,
        field.metadata,
        dictionary
    ]))
}

pub(crate) struct LanceFingerprint<'a> {
    prefix: Fingerprint,
    manifest: &'a Manifest,
    root: &'a str,
}

impl<'a> LanceFingerprint<'a> {
    pub(crate) fn new(manifest: &'a Manifest, root: &'a str) -> Result<Self> {
        let legacy = manifest.should_use_legacy_format();
        let fields = manifest
            .schema
            .fields_pre_order()
            .map(|f| lance_field(f, legacy))
            .collect::<Result<Vec<_>>>()?;
        // Immutable blob descriptors can refer to any registered base. Bind the
        // mapping without reading the descriptors or the referenced objects.
        let mut source = vec![serde_json::json!(root), serde_json::json!(manifest.branch)];
        if manifest.schema.fields_pre_order().any(|f| f.is_blob()) {
            let mut bases: Vec<_> = manifest
                .base_paths
                .iter()
                .map(|(&id, base)| (id, &base.path, base.is_dataset_root))
                .collect();
            bases.sort_unstable_by_key(|b| b.0);
            source.push(serde_json::to_value(bases)?);
        }
        Ok(Self {
            prefix: Fingerprint::new("lance", source, (&manifest.schema.metadata, fields))?,
            manifest,
            root,
        })
    }

    pub(crate) fn calculate(&self, fragment: &Fragment, rows: u64) -> Result<String> {
        // A base may be a dataset root or a raw data directory. Keep path
        // components separate to avoid conflating different storage roots.
        let base = |id| match id {
            None => Ok((self.root, true)),
            Some(id) => self
                .manifest
                .base_paths
                .get(&id)
                .map(|b| (b.path.as_str(), b.is_dataset_root))
                .ok_or_else(|| LanceError::invalid_input(format!("Missing Lance base {id}"))),
        };
        let mut files = Vec::with_capacity(fragment.files.len());
        for file in &fragment.files {
            files.push((
                base(file.base_id)?,
                &file.path,
                file.file_size_bytes.get(),
                file.file_major_version,
                file.file_minor_version,
                file.fields.as_ref(),
                file.column_indices.as_ref(),
            ));
        }
        let deletes = match &fragment.deletion_file {
            Some(file) => {
                let (dir, true) = base(file.base_id)? else {
                    return Err(LanceError::invalid_input("Invalid Lance deletion base"));
                };
                Some((
                    dir,
                    lance_table::io::deletion::relative_deletion_file_path(fragment.id, file),
                ))
            }
            None => None,
        };
        // Opening the fragment loads external row IDs even for physical reads.
        let row_ids = match &fragment.row_id_meta {
            Some(RowIdMeta::External(file)) => Some((&file.path, file.offset, file.size)),
            _ => None,
        };
        Ok(self
            .prefix
            .file((fragment.id, files, row_ids), deletes, rows)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use std::collections::HashMap;
    use std::sync::Arc;

    #[test]
    fn fingerprint_binds_legacy_dictionary_values_in_index_order() {
        let field = ArrowField::new_dictionary("color", DataType::Int32, DataType::Utf8, true);
        let mut field = lance_core::datatypes::Field::try_from(field).unwrap();
        assert!(lance_field(&field, true).is_err());
        let modern = lance_field(&field, false).unwrap();
        let values = |a, b| Arc::new(arrow_array::StringArray::from(vec![a, b])) as ArrayRef;
        field.set_dictionary_values(&values("red", "blue"));
        let original = lance_field(&field, true).unwrap();
        field.dictionary.as_mut().unwrap().offset = 100;
        assert_eq!(lance_field(&field, true).unwrap(), original);
        field.set_dictionary_values(&values("blue", "red"));
        assert_ne!(lance_field(&field, true).unwrap(), original);
        assert_eq!(lance_field(&field, false).unwrap(), modern);
    }

    #[test]
    fn fingerprint_binds_blob_bases_without_opening_blob_objects() {
        use lance_table::format::BasePath;
        let blob = ArrowField::new("blob", DataType::LargeBinary, true).with_metadata(
            HashMap::from([("lance-encoding:blob".into(), "true".into())]),
        );
        let schema =
            lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![blob])).unwrap();
        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            Default::default(),
            Default::default(),
        );
        let hash = |m: &Manifest| {
            LanceFingerprint::new(m, "s3://bucket/table")
                .unwrap()
                .calculate(&Fragment::new(0), 10)
                .unwrap()
        };
        let local = hash(&manifest);
        manifest
            .base_paths
            .insert(7, BasePath::new(7, "s3://bucket/a".into(), None, false));
        let first = hash(&manifest);
        assert_ne!(first, local);
        manifest.base_paths.get_mut(&7).unwrap().path = "s3://bucket/b".into();
        assert_ne!(hash(&manifest), first);
        manifest.base_paths.get_mut(&7).unwrap().path.clear();
        assert_ne!(hash(&manifest), local);
    }

    #[test]
    fn fingerprint_tracks_lance_files_and_delete_bases() {
        use lance_table::format::{BasePath, DataFile, DeletionFile, DeletionFileType};
        let root = "s3://bucket/source";
        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("v", DataType::Int64, true),
        ]);
        let mut manifest = Manifest::new(
            lance_core::datatypes::Schema::try_from(&schema).unwrap(),
            Arc::new(vec![]),
            Default::default(),
            Default::default(),
        );
        let mut f = Fragment::new(3);
        f.files
            .push(DataFile::new("a.lance", vec![0], vec![0], 2, 1, None, None));
        f.files
            .push(DataFile::new("b.lance", vec![1], vec![0], 2, 1, None, None));
        f.deletion_file = Some(DeletionFile {
            read_version: 5,
            id: 42,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
        });
        let hash =
            |m: &Manifest, f: &Fragment| LanceFingerprint::new(m, root).unwrap().calculate(f, 10);
        let original = hash(&manifest, &f).unwrap();
        assert_eq!(
            original,
            "v1:4954fc215f85ea8f2bf603f6844361c15aff91e4e1a7bb22245bcf91653353d2"
        );
        use lance_table::format::ExternalFile;
        f.row_id_meta = Some(RowIdMeta::Inline(vec![1, 2]));
        assert_eq!(hash(&manifest, &f).unwrap(), original);
        let external = |path: &str, offset, size| {
            let mut changed = f.clone();
            changed.row_id_meta = Some(RowIdMeta::External(ExternalFile {
                path: path.into(),
                offset,
                size,
            }));
            hash(&manifest, &changed).unwrap()
        };
        let reference = external("rows.bin", 0, 2);
        assert_ne!(reference, original);
        assert_ne!(reference, external("other.bin", 0, 2));
        assert_ne!(reference, external("rows.bin", 1, 2));
        assert_ne!(reference, external("rows.bin", 0, 3));
        let mut changed = f.clone();
        changed.files[0].file_size_bytes = std::num::NonZero::new(273).into();
        let sized = hash(&manifest, &changed).unwrap();
        assert_ne!(sized, original);
        changed.files[0].file_size_bytes = std::num::NonZero::new(272).into();
        assert_ne!(hash(&manifest, &changed).unwrap(), sized);
        manifest.version += 1;
        assert_eq!(hash(&manifest, &f).unwrap(), original);
        let mut edited = manifest.clone();
        edited.schema.fields[0].id += 10;
        assert_ne!(hash(&edited, &f).unwrap(), original);
        let mut edited = manifest.clone();
        edited.schema.fields[0]
            .metadata
            .insert("comment".into(), "updated".into());
        assert_ne!(hash(&edited, &f).unwrap(), original);
        let mut changed = f.clone();
        changed.files.reverse();
        assert_ne!(hash(&manifest, &changed).unwrap(), original);
        let mut changed = f.clone();
        changed.files[0].column_indices = vec![1].into();
        assert_ne!(hash(&manifest, &changed).unwrap(), original);
        let mut changed = f.clone();
        changed.deletion_file.as_mut().unwrap().id += 1;
        assert_ne!(hash(&manifest, &changed).unwrap(), original);
        f.files[0].base_id = Some(4);
        assert!(hash(&manifest, &f).is_err());
        manifest
            .base_paths
            .insert(4, BasePath::new(4, "s3://bucket/import".into(), None, true));
        let imported = hash(&manifest, &f).unwrap();
        assert_ne!(imported, original);
        f.deletion_file.as_mut().unwrap().base_id = Some(4);
        assert_ne!(hash(&manifest, &f).unwrap(), imported);
    }
}
