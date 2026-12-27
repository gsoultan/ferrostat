//! A [`Group`] whose members are linked by TCP.

use super::tree::Group;
use super::try_vec;
use crate::error::{Result, StatError};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// What a member says first: a mark, then its rank and the group's size.
const HELLO: usize = 16;
const MARK: &[u8; 8] = b"ferrost1";
/// Sums of more bytes than this travel in parts.
const LARGE: usize = 1 << 16;
/// Bytes read or written at once.
const PIECE: usize = 1 << 16;

/// Members on one or several machines, each linked to every other by TCP,
/// that train one model together, each on its own share of the rows.
///
/// Every member calls [`join`](Self::join) with the same addresses and its
/// own place among them, and then the same fit. Sums of few values take
/// about log₂ of the size many exchanges; of large ones every member sends
/// and receives about twice the bytes, whatever the size of the group.
///
/// A member that dies or stalls ends the fit of all others with an error
/// once `patience` is over, so none waits forever. After an error the group
/// can't be used again.
///
/// The link is neither encrypted nor are its members checked beyond their
/// place: use it on a network that you trust.
///
/// ```
/// use ferrostat::ml::{Group, TcpGroup};
/// use std::time::Duration;
///
/// let addresses = ["127.0.0.1:41873".parse().unwrap(), "127.0.0.1:41874".parse().unwrap()];
/// let sums = std::thread::scope(|s| {
///     let members = [0, 1].map(|rank| {
///         s.spawn(move || {
///             let group = TcpGroup::join(rank, &addresses, Duration::from_secs(10))?;
///             let mut v = [1.0 + rank as f64, 10.0];
///             group.sum(&mut v)?;
///             Ok::<_, ferrostat::StatError>(v)
///         })
///     });
///     members.map(|m| m.join().unwrap().unwrap())
/// });
/// assert_eq!(sums, [[3.0, 20.0]; 2]);
/// ```
#[derive(Debug)]
pub struct TcpGroup {
    rank: usize,
    size: usize,
    patience: Duration,
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    /// The link to each member; none to itself.
    links: Vec<Option<TcpStream>>,
    out: Vec<u8>,
    back: Vec<u8>,
    /// Set by the first error, after which members may disagree on what
    /// comes next.
    broken: bool,
}

/// A number as it travels.
trait Word: Copy + Default {
    const SIZE: usize;
    fn put(self, to: &mut [u8]);
    fn take(from: &[u8]) -> Self;
    fn plus(self, other: Self) -> Self;
}

impl Word for f64 {
    const SIZE: usize = 8;
    fn put(self, to: &mut [u8]) {
        to.copy_from_slice(&self.to_le_bytes());
    }
    fn take(from: &[u8]) -> Self {
        let mut b = [0; 8];
        b.copy_from_slice(from);
        Self::from_le_bytes(b)
    }
    fn plus(self, other: Self) -> Self {
        self + other
    }
}

impl Word for i32 {
    const SIZE: usize = 4;
    fn put(self, to: &mut [u8]) {
        to.copy_from_slice(&self.to_le_bytes());
    }
    fn take(from: &[u8]) -> Self {
        let mut b = [0; 4];
        b.copy_from_slice(from);
        Self::from_le_bytes(b)
    }
    fn plus(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
}

impl TcpGroup {
    /// Links this member, the `rank`-th of `addresses` from 0, to all
    /// others, which may start up to `patience` later. `patience` also
    /// bounds how long any later sum may wait without a byte moving.
    pub fn join(rank: usize, addresses: &[SocketAddr], patience: Duration) -> Result<Self> {
        let size = addresses.len();
        let Some(own) = addresses.get(rank) else {
            return Err(StatError::InvalidParameter(
                "a member's rank must be below the number of addresses",
            ));
        };
        if patience.is_zero() {
            return Err(StatError::InvalidParameter("patience must not be zero"));
        }
        let until = Instant::now() + patience;
        let mut links = Vec::with_capacity(size);
        links.resize_with(size, || None);
        let mut hello = [0u8; HELLO];
        hello[..8].copy_from_slice(MARK);
        hello[8..12].copy_from_slice(&(rank as u32).to_le_bytes());
        hello[12..].copy_from_slice(&(size as u32).to_le_bytes());
        // A member calls those before it and is called by those after.
        let listener = if rank + 1 < size {
            let l = TcpListener::bind(own)?;
            l.set_nonblocking(true)?;
            Some(l)
        } else {
            None
        };
        for (address, link) in addresses.iter().zip(&mut links).take(rank) {
            let mut s = loop {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(late());
                }
                match TcpStream::connect_timeout(address, left) {
                    Ok(s) => break s,
                    // It may not listen yet.
                    Err(_) => std::thread::sleep(Duration::from_millis(10).min(left)),
                }
            };
            ready(&s, patience)?;
            s.write_all(&hello)?;
            *link = Some(s);
        }
        if let Some(l) = listener {
            while links.iter().skip(rank + 1).any(Option::is_none) {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(late());
                }
                let mut s = match l.accept() {
                    Ok((s, _)) => s,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    Err(e) => return Err(e.into()),
                };
                s.set_nonblocking(false)?;
                ready(&s, left.min(Duration::from_secs(2)))?;
                // Whatever else calls is not a member.
                let mut said = [0u8; HELLO];
                if s.read_exact(&mut said).is_err() || said[..8] != *MARK {
                    continue;
                }
                let word = |at: usize| i32::take(&said[at..at + 4]) as u32 as usize;
                if word(12) != size {
                    return Err(StatError::InvalidParameter(
                        "a member of the group has another number of addresses",
                    ));
                }
                match links.get_mut(word(8)) {
                    Some(link) if word(8) > rank && link.is_none() => {
                        ready(&s, patience)?;
                        *link = Some(s);
                    }
                    _ => {
                        return Err(StatError::InvalidParameter(
                            "two members of the group have the same rank",
                        ))
                    }
                }
            }
        }
        for s in links.iter().flatten() {
            s.set_nonblocking(true)?;
        }
        Ok(Self {
            rank,
            size,
            patience,
            state: Mutex::new(State {
                links,
                out: Vec::new(),
                back: Vec::new(),
                broken: false,
            }),
        })
    }

    fn add<T: Word>(&self, v: &mut [T]) -> Result<()> {
        if self.size == 1 || v.is_empty() {
            return Ok(());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.broken {
            return Err(StatError::Io(ErrorKind::NotConnected));
        }
        let done = if v.len() * T::SIZE > LARGE {
            self.around(&mut state, v)
        } else {
            self.across(&mut state, v)
        };
        if done.is_err() {
            state.broken = true;
            // The others then fail at once.
            state.links.clear();
        }
        done
    }

    /// Sums by pairs, then pairs of pairs, and so on. Both of a pair add
    /// the same two numbers, so all get the same bits.
    fn across<T: Word>(&self, state: &mut State, v: &mut [T]) -> Result<()> {
        let (rank, whole) = (self.rank, 1 << self.size.ilog2());
        // Those past the last power of two are stood in for.
        if rank >= whole {
            self.swap(state, rank - whole, v, rank - whole, 0)?;
            self.swap::<T>(state, rank - whole, &[], rank - whole, v.len())?;
            take(&state.back, v, |_, b| b);
            return Ok(());
        }
        if rank + whole < self.size {
            self.swap::<T>(state, rank + whole, &[], rank + whole, v.len())?;
            take(&state.back, v, T::plus);
        }
        let mut bit = 1;
        while bit < whole {
            let other = rank ^ bit;
            self.swap(state, other, v, other, v.len())?;
            // The lower's half first, whoever adds.
            if rank < other {
                take(&state.back, v, T::plus);
            } else {
                take(&state.back, v, |a, b| b.plus(a));
            }
            bit <<= 1;
        }
        if rank + whole < self.size {
            self.swap(state, rank + whole, v, rank + whole, 0)?;
        }
        Ok(())
    }

    /// Sums a part of the values at each member, passing them on around a
    /// ring, then passes the finished parts on.
    fn around<T: Word>(&self, state: &mut State, v: &mut [T]) -> Result<()> {
        let (n, k) = (self.size, self.rank);
        let len = v.len();
        let part = |p: usize| (p % n * len / n)..((p % n + 1) * len / n);
        let (next, last) = ((k + 1) % n, (k + n - 1) % n);
        for step in 0..n - 1 {
            let (give, get) = (part(k + n - step), part(k + 2 * n - step - 1));
            self.swap(state, next, &v[give], last, get.len())?;
            take(&state.back, &mut v[get], |a, b| b.plus(a));
        }
        for step in 0..n - 1 {
            let (give, get) = (part(k + 1 + n - step), part(k + n - step));
            self.swap(state, next, &v[give], last, get.len())?;
            take(&state.back, &mut v[get], |_, b| b);
        }
        Ok(())
    }

    /// Sends `give` to member `to` while it receives `get` values from
    /// member `from` into `state.back`.
    fn swap<T: Word>(
        &self,
        state: &mut State,
        to: usize,
        give: &[T],
        from: usize,
        get: usize,
    ) -> Result<()> {
        let State {
            links, out, back, ..
        } = state;
        fit(out, give.len() * T::SIZE)?;
        fit(back, get * T::SIZE)?;
        for (o, v) in out.chunks_exact_mut(T::SIZE).zip(give) {
            v.put(o);
        }
        let link = |m: usize| {
            let link = links.get(m).and_then(Option::as_ref);
            link.ok_or(StatError::Io(ErrorKind::NotConnected))
        };
        let (mut tx, mut rx) = (link(to)?, link(from)?);
        let (mut sent, mut got, mut idle) = (0, 0, 0u32);
        let mut moved = Instant::now();
        while sent < out.len() || got < back.len() {
            let mut any = false;
            if sent < out.len() {
                let end = out.len().min(sent + PIECE);
                let n = now(tx.write(&out[sent..end]))?;
                sent += n;
                any |= n > 0;
            }
            if got < back.len() {
                let end = back.len().min(got + PIECE);
                let n = now(rx.read(&mut back[got..end]))?;
                got += n;
                any |= n > 0;
            }
            if any {
                (idle, moved) = (0, Instant::now());
                continue;
            }
            // An answer is often on its way, so look again at once, then
            // leave the core to others.
            idle += 1;
            if idle > 200 {
                if moved.elapsed() > self.patience {
                    return Err(late());
                }
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::thread::yield_now();
            }
        }
        Ok(())
    }
}

/// The error of a wait that took too long.
fn late() -> StatError {
    StatError::Io(ErrorKind::TimedOut)
}

/// Sets a new link up.
fn ready(s: &TcpStream, patience: Duration) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(patience))?;
    s.set_write_timeout(Some(patience))?;
    Ok(())
}

/// How many bytes moved, 0 if none can now.
fn now(done: std::io::Result<usize>) -> Result<usize> {
    match done {
        Ok(0) => Err(StatError::Io(ErrorKind::UnexpectedEof)),
        Ok(n) => Ok(n),
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => Ok(0),
        Err(e) => Err(e.into()),
    }
}

/// Makes `buf` `len` long; its values are stale.
fn fit(buf: &mut Vec<u8>, len: usize) -> Result<()> {
    if buf.capacity() < len {
        *buf = try_vec(len, 0u8)?;
    }
    buf.resize(len, 0);
    Ok(())
}

/// Joins what came to `v` by `f`.
fn take<T: Word>(back: &[u8], v: &mut [T], f: impl Fn(T, T) -> T) {
    for (v, b) in v.iter_mut().zip(back.chunks_exact(T::SIZE)) {
        *v = f(*v, T::take(b));
    }
}

impl Group for TcpGroup {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn sum(&self, v: &mut [f64]) -> Result<()> {
        self.add(v)
    }
    fn sum_whole(&self, v: &mut [i32]) -> Result<()> {
        self.add(v)
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_wrap)]
mod tests {
    use super::*;

    fn addresses(n: usize) -> Vec<SocketAddr> {
        // Free ones, held together so that they differ.
        let held: Vec<_> = (0..n)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        held.iter().map(|l| l.local_addr().unwrap()).collect()
    }

    fn group<T: Send>(n: usize, f: impl Fn(TcpGroup) -> T + Sync) -> Vec<T> {
        let at = addresses(n);
        std::thread::scope(|s| {
            let all: Vec<_> = (0..n)
                .map(|rank| {
                    let (at, f) = (&at, &f);
                    s.spawn(move || f(TcpGroup::join(rank, at, Duration::from_secs(20)).unwrap()))
                })
                .collect();
            all.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn every_member_gets_the_same_sums() {
        for n in 1..=5 {
            // Few values, as many as members, and enough to go in parts.
            for len in [0, 1, 3, 8_192, 8_193, 100_003] {
                let value = |rank: usize, i: usize| 1.0 / (1 + rank * 7 + i) as f64;
                let all = group(n, |g| {
                    let mut v: Vec<f64> = (0..len).map(|i| value(g.rank(), i)).collect();
                    let mut w: Vec<i32> = (0..len as i32).map(|i| i * g.rank() as i32).collect();
                    g.sum(&mut v).unwrap();
                    g.sum_whole(&mut w).unwrap();
                    (v, w)
                });
                let ranks = (n * (n - 1) / 2) as i32;
                for (v, w) in &all {
                    assert_eq!((v, w), (&all[0].0, &all[0].1), "{n} members, {len} values");
                    for (i, (v, &w)) in v.iter().zip(w).enumerate() {
                        let sum: f64 = (0..n).map(|r| value(r, i)).sum();
                        assert!((v - sum).abs() < 1e-14 * sum, "{v}, not {sum}");
                        assert_eq!(w, i as i32 * ranks);
                    }
                }
            }
        }
    }

    #[test]
    fn a_member_that_leaves_or_stalls_ends_the_sum() {
        let at = addresses(2);
        let short = Duration::from_millis(300);
        std::thread::scope(|s| {
            let gone = s.spawn(|| drop(TcpGroup::join(1, &at, short).unwrap()));
            let g = TcpGroup::join(0, &at, short).unwrap();
            gone.join().unwrap();
            assert!(g.sum(&mut [1.0]).is_err());
            assert_eq!(
                g.sum(&mut [1.0]),
                Err(StatError::Io(ErrorKind::NotConnected))
            );
        });
        let at = addresses(2);
        std::thread::scope(|s| {
            let silent = s.spawn(|| {
                let g = TcpGroup::join(1, &at, short).unwrap();
                std::thread::sleep(3 * short);
                g
            });
            let g = TcpGroup::join(0, &at, short).unwrap();
            assert_eq!(g.sum(&mut [1.0]), Err(late()));
            silent.join().unwrap();
        });
        // Nobody else comes.
        let r = TcpGroup::join(0, &addresses(2), short);
        assert!(matches!(r, Err(StatError::Io(ErrorKind::TimedOut))));
        assert!(TcpGroup::join(2, &addresses(2), short).is_err());
    }

    #[test]
    fn strangers_are_turned_away() {
        let at = addresses(2);
        std::thread::scope(|s| {
            let first = s.spawn(|| TcpGroup::join(0, &at, Duration::from_secs(20)).unwrap());
            let mut other = loop {
                if let Ok(s) = TcpStream::connect(at[0]) {
                    break s;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            other.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
            let second = TcpGroup::join(1, &at, Duration::from_secs(20)).unwrap();
            let first = first.join().unwrap();
            let sum = s.spawn(move || {
                let mut v = [2.0];
                second.sum(&mut v).unwrap();
                v
            });
            let mut v = [1.0];
            first.sum(&mut v).unwrap();
            assert_eq!((v, sum.join().unwrap()), ([3.0], [3.0]));
        });
    }
}
