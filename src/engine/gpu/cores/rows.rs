//! The kernels that make records of rows, and put them in orders.

/// The records of `@rows` rows from `@first` on: what each is to say, then two
/// places in columns to a word, in steps from 0 at the first knot.
///
/// Buffers: the table; the rows' numbers in the table's order with what they are
/// to say after them, where each piece starts and one over its length, and of
/// each column that enters its number in the table and its pieces.
pub(super) const PLACE: &str = "
	if (gid >= uint(@rows)) return;
	uint from = gid * uint(@d + 1), to = (uint(@first) + gid) * uint(@stride);
	o0[to] = int(ubits(i0[from + uint(@d)]));
	EACH(w, @stride - 1) {
		uint both = 0u;
		EACH(h, 2) {
			int c = 2 * w + h;
			if (c >= @d) continue;
			float x = i0[from + uint(i2[2 * c])], sum = 0.0f;
			EACH(k, i2[2 * c + 1]) {
				int at = 2 * (c * PIECES + k);
				float share = (x - i1[at]) * i1[at + 1];
				sum += share < 0.0f ? 0.0f : share > 1.0f ? 1.0f : share;
			}
			both |= uint(sum * STEPS + 0.5f) << uint(16 * h);
		}
		o0[to + 1u + uint(w)] = int(both);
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
