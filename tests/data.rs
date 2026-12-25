//! Batches: their order against mimir's, and every source of them.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::data::{
    mnist, read_csv, read_idx, Classes, CsvShards, Dataset, Labels, ParquetShards, Rows, Slices,
    Source, Stats, Stream, Synthetic, Targets, Tensors,
};
use ferrostat::tensor::Tensor;
use ferrostat::{Result, StatError};
use std::path::PathBuf;

/// A directory that is removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("ferrostat-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    fn write(&self, name: &str, b: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, b).unwrap();
        p
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The inputs and targets of an epoch, and the sizes of its batches.
fn epoch(d: &mut impl Dataset, n: u64) -> Result<(Vec<f32>, Vec<f32>, Vec<usize>)> {
    let (mut x, mut y, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
    d.start(n)?;
    while let Some(b) = d.next()? {
        x.extend_from_slice(b.x);
        match b.y {
            Targets::Values(_, v) => y.extend_from_slice(v),
            Targets::Classes(c) => y.extend(c.iter().map(|&c| c as f32)),
        }
        sizes.push(b.len());
    }
    assert!(d.next()?.is_none());
    Ok((x, y, sizes))
}

/// A hash of the bits of every batch, and the number of examples.
fn hash(d: &mut impl Dataset, epoch: u64) -> (usize, u64) {
    let (mut h, mut n) = (0xcbf2_9ce4_8422_2325u64, 0);
    let mut add = |v: u32| h = (h ^ u64::from(v)).wrapping_mul(0x100_0000_01b3);
    d.start(epoch).unwrap();
    while let Some(b) = d.next().unwrap() {
        let Targets::Values(_, y) = b.y else {
            panic!("classes")
        };
        b.x.iter().chain(y).for_each(|v| add(v.to_bits()));
        add(y.len() as u32);
        n += y.len();
    }
    (n, h)
}

#[test]
fn streams_give_the_batches_of_mimir() {
    let s = Synthetic::new(20_000, 5, 7, 3);
    for threads in [1, 3, 4, 9] {
        let new = || Stream::new(s.clone()).batch(64).prefetch(threads);
        let mut a = new();
        let mut b = new().shuffle(42).shuffle_buffer(1000);
        let mut c = new()
            .batch(100)
            .shuffle(42)
            .shuffle_buffer(3000)
            .drop_last();
        let mut d = new().shuffle(7).shuffle_buffer(0);
        let mut e = new().batch(4096).shuffle(7).shuffle_buffer(50_000);
        for _ in 0..2 {
            assert_eq!(hash(&mut a, 0), (20_000, 0xd75b_cd1c_075e_1c91));
            assert_eq!(hash(&mut b, 0), (20_000, 0xf307_4c5e_1900_d74f));
            assert_eq!(hash(&mut c, 3), (20_000, 0x7f98_ec98_c0d5_c5c1));
            assert_eq!(hash(&mut d, 1), (20_000, 0x1f0e_84c7_fc7e_660d));
            assert_eq!(hash(&mut e, 1), (20_000, 0x9dfd_46da_5673_c7cb));
        }
        let st = Stats::of(&s, threads).unwrap();
        assert_eq!(st.rows, 20_000);
        let mean = [
            0.003_825_002_8,
            0.002_789_139,
            0.000_739_050_9,
            0.002_047_597,
            0.001_054_432,
        ];
        assert_eq!(st.mean, mean);
        assert_eq!(
            st.std,
            [
                0.575_530_6,
                0.575_944_6,
                0.581_500_65,
                0.577_105_1,
                0.577_840_15
            ]
        );
        assert_eq!(
            st.min,
            [
                -0.999_953_3,
                -0.999_657_87,
                -0.999_925_26,
                -0.999_937,
                -0.999_964_7
            ]
        );
        assert_eq!(
            st.max,
            [
                0.999_994_8,
                0.999_978_96,
                0.999_929_37,
                0.999_958_8,
                0.999_865_9
            ]
        );
        let mut n = new().normalize(&st);
        assert_eq!(hash(&mut n, 0), (20_000, 0xffdb_ba6c_46bf_d8e4));
    }
}

#[test]
fn tensors_give_the_batches_of_mimir() {
    let x = Tensor::from_vec(&[10, 1], (0..10u8).map(f32::from).collect()).unwrap();
    let classes: Vec<usize> = (0..10).collect();
    let a = Tensors::new(x.clone(), x.clone()).unwrap();
    for d in [a, Tensors::new(x, classes).unwrap()] {
        let mut s = d.clone().batch(4).shuffle(5);
        let (x, y, n) = epoch(&mut s, 0).unwrap();
        assert_eq!(x, [3., 1., 5., 2., 6., 8., 7., 0., 9., 4.]);
        assert_eq!((x, n), (y, vec![4, 4, 2]));
        assert_eq!(s.batches(), 3);
        let mut s = s.drop_last();
        let (x, y, n) = epoch(&mut s, 1).unwrap();
        assert_eq!(x, [9., 1., 6., 8., 2., 0., 5., 3.]);
        assert_eq!((x, n), (y, vec![4, 4]));
        assert_eq!(s.batches(), 2);
        let (x, _, n) = epoch(&mut d.clone().batch(100), 0).unwrap();
        assert_eq!(x, (0..10u8).map(f32::from).collect::<Vec<_>>());
        assert_eq!(n, [10]);
        assert!(d.batch(0).start(0).is_err());
    }
    let x = Tensor::from_vec(&[2, 1], vec![0.0; 2]).unwrap();
    assert!(Tensors::new(x, vec![1]).is_err());
}

#[test]
fn an_epoch_may_be_left_at_any_time() {
    let mut s = Stream::new(Synthetic::new(100_000, 3, 40, 1))
        .batch(50)
        .shuffle(1)
        .shuffle_buffer(500)
        .prefetch(3);
    let whole = hash(&mut s, 6);
    for i in 0..40 {
        s.start(i).unwrap();
        for _ in 0..i * i {
            s.next().unwrap();
        }
    }
    assert_eq!(hash(&mut s, 6), whole);
    s.start(3).unwrap();
    s.next().unwrap();
    drop(s);
}

/// A source whose shard 3 fails.
#[derive(Debug, Clone)]
struct Broken(u8);

#[derive(Default)]
struct BrokenRows(usize, u8);

impl Source for Broken {
    type Rows = BrokenRows;
    fn shards(&self) -> usize {
        8
    }
    fn features(&self) -> usize {
        1
    }
    fn open(&self, shard: usize, rows: &mut BrokenRows) -> Result<()> {
        *rows = BrokenRows(if shard == 3 { 1000 } else { 5 }, self.0);
        assert!(shard != 3 || self.0 != 1, "opened");
        Ok(())
    }
}

impl Rows for BrokenRows {
    fn read(&mut self, _: &mut [f32], y: &mut [f32]) -> Result<usize> {
        match (self.0, self.1) {
            (1000, 0) => Err(StatError::EmptyInput),
            (1000, 2) => panic!("read"),
            (1000, _) => Ok(y.len() + 1),
            _ => Ok(std::mem::take(&mut self.0)),
        }
    }
}

#[test]
fn sources_that_fail_or_panic_are_errors() {
    std::panic::set_hook(Box::new(|_| {}));
    for kind in 0..4 {
        assert!(Stats::of(&Broken(kind), 3).is_err());
        let mut s = Stream::new(Broken(kind)).batch(4).prefetch(3);
        for _ in 0..3 {
            s.start(0).unwrap();
            // Three shards of 5 come first.
            for _ in 0..3 {
                assert_eq!(s.next().unwrap().unwrap().len(), 4);
            }
            let e = s.next().unwrap_err();
            assert_eq!(e == StatError::EmptyInput, kind == 0, "{e}");
            assert!(s.next().unwrap().is_none());
        }
    }
    let _ = std::panic::take_hook();
}

#[test]
fn streams_reject_what_cannot_be() {
    let s = || Stream::new(Slices::new(1, vec![(vec![0.5, 1.0], vec![0.5, 2.0])]).unwrap());
    assert!(s().batch(0).start(0).is_err());
    assert!(s().prefetch(0).start(0).is_err());
    assert!(s().batch(usize::MAX).start(0).is_err());
    assert!(s()
        .shuffle(1)
        .shuffle_buffer(usize::MAX / 8)
        .start(0)
        .is_err());
    assert!(epoch(&mut s().classes(), 0).is_err());
    let st = Stats::of(&Synthetic::new(10, 2, 1, 0), 1).unwrap();
    assert!(s().normalize(&st).start(0).is_err());
    assert!(Slices::new(2, vec![(vec![0.0; 3], vec![0.0; 2])]).is_err());
    assert!(Slices::new(2, vec![]).is_err());
    assert!(s().next().unwrap().is_none());
}

const HEAD: &str = "\u{feff}a,\"kind\",\"b \"\"x\"\"\"\r\n";

#[test]
fn csv_shards() {
    let dir = Dir::new("csv");
    let one = dir.write(
        "1.csv",
        format!("{HEAD}1,cat,2.5\r\n\r\n-3e2,\"d\"\"og\",\"4\"\r\n"),
    );
    let two = dir.write("2.csv", format!("{HEAD}7,cat,8"));
    let names = Classes::Named(vec!["cat".into(), "d\"og".into()]);
    let s = CsvShards::new([&one, &two], "kind", &names).unwrap();
    assert_eq!(s.names(), ["a", "b \"x\""]);
    let mut d = Stream::new(s).batch(2).classes();
    for _ in 0..2 {
        let (x, y, n) = epoch(&mut d, 0).unwrap();
        assert_eq!(x, [1.0, 2.5, -300.0, 4.0, 7.0, 8.0]);
        assert_eq!((y, n), (vec![0.0, 1.0, 0.0], vec![2, 1]));
    }

    let at = |text: &str, target: &str, classes: &Classes| {
        let p = dir.write("bad.csv", text);
        let s = CsvShards::new([&one, &p], target, classes).unwrap();
        match epoch(&mut Stream::new(s), 0) {
            Err(StatError::BadData {
                shard: 1,
                row,
                column,
                ..
            }) => (row, column),
            r => panic!("{r:?}"),
        }
    };
    for (line, column) in [
        ("1,cat,x", 2),
        ("1,cat,NaN", 2),
        ("1e99,cat,1", 0),
        ("1,cow,1", 1),
        ("1,cat", 2),
        ("1,cat,1,2", 3),
        ("1,\"cat,1", 1),
        ("1,ca\"t,1", 1),
        ("1,\"cat\"x,1", 2),
    ] {
        assert_eq!(
            at(&format!("{HEAD}1,cat,1\n\n{line}\n"), "kind", &names),
            (4, column),
            "{line}"
        );
    }
    assert_eq!(at("a,kind,c\n1,cat,1\n", "kind", &names), (1, 2));
    assert_eq!(at("", "kind", &names), (0, 0));

    let new = |t: &str, c: &Classes| CsvShards::new([&one], t, c).map(|_| ());
    assert!(new("none", &names).is_err());
    assert!(new("kind", &Classes::Found).is_err());
    assert!(new("kind", &Classes::Named(vec!["a".into(), "a".into()])).is_err());
    assert!(CsvShards::new(Vec::<PathBuf>::new(), "kind", &names).is_err());
    let gone = CsvShards::new([dir.0.join("gone")], "kind", &names);
    assert!(matches!(
        gone,
        Err(StatError::Io(std::io::ErrorKind::NotFound))
    ));
}

#[test]
fn long_csv_files() {
    use std::fmt::Write;
    let dir = Dir::new("long");
    let mut text = String::from("x,y,z\n");
    let mut want = Vec::new();
    for i in 0..60_000 {
        let (a, b) = (i as f32 * 0.37 - 5e3, 1.0 / (i as f32 + 0.5));
        writeln!(text, "{a},{i},{b}").unwrap();
        want.extend([a, b]);
    }
    let s = CsvShards::new([dir.write("a.csv", text)], "y", &Classes::Numbers).unwrap();
    let (x, y, _) = epoch(&mut Stream::new(s).batch(999), 0).unwrap();
    assert!(x == want);
    assert!(y.iter().enumerate().all(|(i, &v)| v == i as f32));

    let gz = [fixture("table.csv.gz"), fixture("table.csv.gz")];
    let s = CsvShards::new(gz, "b", &Classes::Numbers).unwrap();
    let (x, y, _) = epoch(&mut Stream::new(s).prefetch(1), 0).unwrap();
    assert_eq!(x.len(), 10_000);
    for (i, (x, y)) in x.iter().zip(&y).enumerate() {
        let i = i % 5000;
        assert_eq!((*x, *y), (i as f32 + 0.25, (i % 3) as f32));
    }
}

#[test]
fn csv_tables() {
    let read = |s: &'static str, t: &str, c: &Classes| read_csv(s.as_bytes(), t, c);
    let t = read("a,b\n1,2\n3,4.5\n", "b", &Classes::Numbers).unwrap();
    assert_eq!(
        (t.x.data(), &t.features[..]),
        (&[1.0, 3.0][..], &["a".into()][..])
    );
    assert_eq!(
        t.y,
        Labels::Values(Tensor::from_vec(&[2], vec![2.0, 4.5]).unwrap())
    );
    assert!(t.classes.is_empty());

    let text = "a,b\n1,\"two\nlines\"\n3,b\n4,\"two\nlines\"\n";
    let t = read(text, "b", &Classes::Numbers).unwrap();
    assert_eq!(t.y, Labels::Classes(vec![1, 0, 1]));
    assert_eq!(t.classes, ["b", "two\nlines"]);
    let t = read("a,b\n1,2\n3,10\n", "b", &Classes::Found).unwrap();
    assert_eq!(
        (t.y, &t.classes[..]),
        (Labels::Classes(vec![1, 0]), &["10".into(), "2".into()][..])
    );
    let names = Classes::Named(vec!["2".into(), "10".into()]);
    let t = read("a,b\n1,2\n3,10\n", "b", &names).unwrap();
    assert_eq!(t.y, Labels::Classes(vec![0, 1]));

    let bad = |s, row, column| match read(s, "b", &names) {
        Err(StatError::BadData {
            row: r, column: c, ..
        }) => assert_eq!((r, c), (row, column)),
        r => panic!("{r:?}"),
    };
    bad("a,b\n1,2\n1,3\n", 3, 1);
    bad("a,b\nx,2\n", 2, 0);
    bad("a,b\n1,\"2\n", 2, 1);
    let e = read("a,b\n1,2\n1,inf\n", "b", &Classes::Numbers);
    assert!(matches!(
        e,
        Err(StatError::BadData {
            row: 3,
            column: 1,
            ..
        })
    ));
    assert_eq!(read("a,b\n", "b", &names), Err(StatError::EmptyInput));
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn parquet_shards() {
    let names = Classes::Named(["cat", "dog", "emu"].map(String::from).to_vec());
    let path = fixture("table_full.parquet");
    let s = ParquetShards::new([&path, &path], "kind", &names).unwrap();
    assert_eq!((s.shards(), s.names()), (8, vec!["a", "b", "c", "d"]));
    let mut d = Stream::new(s).batch(128).classes();
    for _ in 0..2 {
        let (x, y, _) = epoch(&mut d, 0).unwrap();
        assert_eq!((x.len(), y.len()), (8000, 2000));
        for (i, (x, y)) in x.as_chunks::<4>().0.iter().zip(y).enumerate() {
            let i = i % 1000;
            let v = i as f64;
            let want = [
                v * 0.5 - 3.0,
                v * v - 7.0,
                f64::from(u8::from(i % 3 == 0)),
                (v * 37.0 - 500.0) / 100.0,
            ];
            assert_eq!((*x, y), (want.map(|v| v as f32), (i * 7 % 3) as f32));
        }
    }
    // Example 700 has no value in the last column.
    let s = ParquetShards::new([fixture("table.parquet")], "kind", &names).unwrap();
    let e = epoch(&mut Stream::new(s), 0);
    assert!(
        matches!(
            e,
            Err(StatError::BadData {
                shard: 2,
                row: 700,
                column: 5,
                ..
            })
        ),
        "{e:?}"
    );
    let few = Classes::Named(vec!["cat".into(), "dog".into()]);
    let s = ParquetShards::new([&path], "kind", &few).unwrap();
    let e = epoch(&mut Stream::new(s), 0);
    assert!(
        matches!(
            e,
            Err(StatError::BadData {
                shard: 0,
                row: 2,
                column: 2,
                ..
            })
        ),
        "{e:?}"
    );

    let new = |f: &str, t: &str, c: &Classes| ParquetShards::new([fixture(f)], t, c).map(|_| ());
    assert!(new("table.parquet", "kind", &Classes::Numbers).is_err());
    assert!(new("table.parquet", "a", &Classes::Numbers).is_err());
    assert!(new("table.parquet", "a", &names).is_err());
    assert!(new("table.parquet", "none", &names).is_err());
    assert!(new("lines.gz", "a", &names).is_err());
    assert!(ParquetShards::new([path, fixture("table.parquet")], "kind", &names).is_err());
    assert!(ParquetShards::new(Vec::<PathBuf>::new(), "kind", &names).is_err());
}

#[test]
fn parquet_files_that_change() {
    let dir = Dir::new("change");
    let names = Classes::Named(["cat", "dog", "emu"].map(String::from).to_vec());
    let b = std::fs::read(fixture("table_full.parquet")).unwrap();
    let p = dir.write("a.parquet", &b);
    let s = ParquetShards::new([&p], "kind", &names).unwrap();
    let mut d = Stream::new(s);
    assert!(epoch(&mut d, 0).is_ok());
    std::fs::write(&p, &b[..b.len() - 1]).unwrap();
    assert!(epoch(&mut d, 0).is_err());
}

#[test]
fn digits() {
    let dir = Dir::new("idx");
    let mut images = vec![0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2];
    images.extend([0, 255, 51, 102]);
    let labels = [0, 0, 8, 1, 0, 0, 0, 2, 7, 9];
    for n in ["train", "t10k"] {
        dir.write(&format!("{n}-images-idx3-ubyte"), &images);
        dir.write(&format!("{n}-labels-idx1-ubyte"), labels);
    }
    let (train, test) = mnist(&dir.0).unwrap();
    assert_eq!(train.x().shape().dims(), [2, 1, 1, 2]);
    assert_eq!(train.x().data(), [0.0, 1.0, 0.2, 0.4]);
    assert_eq!(test.y(), &Labels::Classes(vec![7, 9]));
    for cut in 0..images.len() {
        assert!(read_idx(dir.write("cut", &images[..cut])).is_err());
    }
    assert!(
        read_idx(dir.write("huge", [0, 0, 8, 2, 255, 255, 255, 255, 255, 255, 255, 255])).is_err()
    );
    assert!(matches!(mnist(dir.0.join("none")), Err(StatError::Io(_))));
    // Compressed with gzip, by whatever name.
    let gz = dir.write("text.gz", include_bytes!("fixtures/lines.gz"));
    assert!(matches!(read_idx(gz), Err(StatError::InvalidParameter(_))));
}
