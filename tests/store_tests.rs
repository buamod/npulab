use std::fs;

use npulab::bench::BenchStore;
use npulab::store::write_atomic;
use tempfile::tempdir;

#[test]
fn corrupt_store_is_kept_aside_instead_of_overwritten() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("benchmarks.json");
    fs::write(&path, "{not json").expect("write");

    let err = BenchStore::load(&path).expect_err("corrupt store must not load");
    assert!(err.contains("moved to"), "err: {err}");

    let kept: Vec<_> = fs::read_dir(dir.path())
        .expect("read_dir")
        .map(|e| e.expect("entry").path())
        .collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(fs::read_to_string(&kept[0]).expect("read"), "{not json");
}

#[test]
fn write_atomic_replaces_contents_without_leaving_temp_files() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("nested/store.json");
    write_atomic(&path, "[1]").expect("first");
    write_atomic(&path, "[2]").expect("second");

    assert_eq!(fs::read_to_string(&path).expect("read"), "[2]");
    assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
}
