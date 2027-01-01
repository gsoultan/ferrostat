//! The kernels that make records of rows, and put them in orders.

/// The records of `@rows` rows from `@first` on, as the thread of a wave that
/// takes columns `2 * l` and one on of each 8 wants them: two places to a word,
/// in steps from 0 at the first knot, by 32 columns, then `l`, then 8 of these
/// columns. After the last 8 comes what the row is to say, for each `l`.
///
/// Buffers: the table; the rows' numbers in the table's order with what they are
/// to say after them, where each piece starts and one over its length, and of
/// each column that enters its number in the table and its pieces.
pub(super) const PLACE: &str = "
	if (gid >= uint(@rows)) return;
	uint from = gid * uint(@d + 1), to = (uint(@first) + gid) * uint(@stride);
	int blocks = (@d + 7) / 8 + 1;
	EACH(w, 4 * blocks) {
		int n = w / 4, l = w % 4, left = blocks - n / 4 * 4;
		uint both = n + 1 < blocks ? 0u : ubits(i0[from + uint(@d)]);
		EACH(h, 2) {
			int c = 8 * n + 2 * l + h;
			if (c >= @d || n + 1 == blocks) continue;
			float x = i0[from + uint(i2[2 * c])], sum = 0.0f;
			EACH(k, i2[2 * c + 1]) {
				int at = 2 * (c * PIECES + k);
				float share = (x - i1[at]) * i1[at + 1];
				sum += share < 0.0f ? 0.0f : share > 1.0f ? 1.0f : share;
			}
			sum = sum * STEPS + 0.5f;
			both |= (sum < 65535.0f ? uint(sum) : 65535u) << uint(16 * h);
		}
		o0[to + uint(n / 4 * 16 + (left > 2 ? 4 : left) * l + n % 4)] = int(both);
	}
";

/// The rows in an order for each network, which `@low` and `@high` choose: the
/// numbers below a power of two, stirred, as often as it takes to get to one
/// that there is.
pub(super) const SHUFFLE: &str = "
	if (gid >= uint(@nets) * uint(@rows)) return;
	uint net = gid / uint(@rows), v = gid % uint(@rows), n = uint(@rows);
	int bits = 2;
	while (bits < 31 && 1u << bits < n) bits++;
	int low = bits / 2;
	uint a = (1u << low) - 1u, b = (1u << (bits - low)) - 1u;
	do {
		uint l = v & a, r = v >> low, key = uint(@low) + net * 0x9e3779b9u;
		EACH(i, 4) {
			l ^= mix(r + key) & a;
			key = key * 0x915f77f5u + uint(@high);
			r ^= mix(l + key) & b;
			key = key * 0x915f77f5u + uint(@high);
		}
		v = r << low | l;
	} while (v >= n);
	o0[gid] = int(v);
";
pub(super) const MIX: &str = "
DECL uint mix(uint x) {
	x = (x ^ x >> 16) * 0x45d9f3bu;
	x = (x ^ x >> 15) * 0x2c1b3c6du;
	return x ^ x >> 14;
}
";
