//! Fancy magic bitboards: one multiply, shift and table read per slider.
//!
//! The multipliers were found once by random search; `build` rejects any
//! destructive collision, so a wrong constant cannot return a wrong attack.
use std::sync::LazyLock;

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    factor: u64,
    shift: u32,
    offset: u32,
}

impl Magic {
    #[inline(always)]
    fn index(&self, occupied: u64) -> usize {
        self.offset as usize
            + ((occupied & self.mask).wrapping_mul(self.factor) >> self.shift) as usize
    }
}

const ROOK_STEPS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_STEPS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Squares reached along each ray, including the first blocker. With
/// `inner`, the last square of every ray is left out: a piece on the edge
/// never hides anything, so it is irrelevant to the table index.
const fn walk(square: usize, occupied: u64, steps: &[(i8, i8); 4], inner: bool) -> u64 {
    let mut attacks = 0;
    let mut direction = 0;
    while direction < 4 {
        let (df, dr) = steps[direction];
        let mut file = (square % 8) as i8 + df;
        let mut rank = (square / 8) as i8 + dr;
        while file >= 0 && file < 8 && rank >= 0 && rank < 8 {
            let next_file = file + df;
            let next_rank = rank + dr;
            let last = next_file < 0 || next_file >= 8 || next_rank < 0 || next_rank >= 8;
            if inner && last {
                break;
            }
            let target = 1u64 << (rank * 8 + file);
            attacks |= target;
            if occupied & target != 0 {
                break;
            }
            file = next_file;
            rank = next_rank;
        }
        direction += 1;
    }
    attacks
}

const fn magics(factors: &[u64; 64], steps: &[(i8, i8); 4], base: u32) -> ([Magic; 64], u32) {
    let mut table = [Magic {
        mask: 0,
        factor: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let mut offset = base;
    let mut square = 0;
    while square < 64 {
        let mask = walk(square, 0, steps, true);
        table[square] = Magic {
            mask,
            factor: factors[square],
            shift: 64 - mask.count_ones(),
            offset,
        };
        offset += 1 << mask.count_ones();
        square += 1;
    }
    (table, offset)
}

const ROOK_LAYOUT: ([Magic; 64], u32) = magics(&ROOK_FACTORS, &ROOK_STEPS, 0);
const BISHOP_LAYOUT: ([Magic; 64], u32) = magics(&BISHOP_FACTORS, &BISHOP_STEPS, ROOK_LAYOUT.1);
static ROOK: [Magic; 64] = ROOK_LAYOUT.0;
static BISHOP: [Magic; 64] = BISHOP_LAYOUT.0;
const TABLE_LEN: usize = BISHOP_LAYOUT.1 as usize;

static ATTACKS: LazyLock<Box<[u64]>> = LazyLock::new(build);

fn build() -> Box<[u64]> {
    let mut table = vec![0u64; TABLE_LEN];
    for (magics, steps) in [(&ROOK, &ROOK_STEPS), (&BISHOP, &BISHOP_STEPS)] {
        for (square, magic) in magics.iter().enumerate() {
            let mut subset = 0u64;
            loop {
                // A slider always attacks some square, so zero marks "unset".
                let attacks = walk(square, subset, steps, false);
                let slot = &mut table[magic.index(subset)];
                assert!(*slot == 0 || *slot == attacks, "magic collision");
                *slot = attacks;
                subset = subset.wrapping_sub(magic.mask) & magic.mask;
                if subset == 0 {
                    break;
                }
            }
        }
    }
    table.into_boxed_slice()
}

#[inline(always)]
pub(super) fn rook(square: u8, occupied: u64) -> u64 {
    ATTACKS[ROOK[usize::from(square & 63)].index(occupied)]
}

#[inline(always)]
pub(super) fn bishop(square: u8, occupied: u64) -> u64 {
    ATTACKS[BISHOP[usize::from(square & 63)].index(occupied)]
}

const ROOK_FACTORS: [u64; 64] = [
    0x2080002080400010,
    0x00c0002001401000,
    0x2100110008402002,
    0x0880080081041000,
    0x0200020020041008,
    0x2300040008010012,
    0x0c00283004008201,
    0x0180010000407a80,
    0x0168800080400020,
    0x0010400040201000,
    0x1001002001001048,
    0x1001002408100100,
    0x0801000408010012,
    0x4001000209000400,
    0x08a20004c8020001,
    0x2002801145002280,
    0x0080860021004200,
    0x001000c009402002,
    0x00b0002004002800,
    0x100a808010020800,
    0x8101010008000410,
    0x0244008002000480,
    0x0000040010810208,
    0x2000020000448534,
    0x4104400480008033,
    0x0000810100204000,
    0x0440430900200010,
    0x4600240900100100,
    0x0060080080040080,
    0x0001000300080400,
    0x0004084400011002,
    0x0023040200008041,
    0x0580050043002080,
    0x0400804002802008,
    0x0001002001004010,
    0x1000200901001000,
    0x4410800801800c00,
    0xa012003806001004,
    0x0020100104008802,
    0x0004808402000041,
    0x0010400170898000,
    0x0080500020004004,
    0x1040408012020020,
    0x8010040008004040,
    0x2001080100110004,
    0x0000020004008080,
    0x0021010810040002,
    0x0800008c43020024,
    0x0000800021005100,
    0x0070201040008080,
    0x0000d04282006a00,
    0x0010014400080240,
    0x0001080110050100,
    0x0012000810240600,
    0x0402000801040200,
    0x028100108a004100,
    0x0050800300102045,
    0x8208210040120882,
    0x8010600101183441,
    0x020b000910006045,
    0x0241001002480005,
    0x0081000400880241,
    0x0000009008024124,
    0x0048122980410402,
];
const BISHOP_FACTORS: [u64; 64] = [
    0x0848020822040013,
    0x8010a40085821200,
    0x0008008430840822,
    0x0808048108040000,
    0x1304042100008104,
    0x5001012010204023,
    0x81048801b8200420,
    0x200a008084012000,
    0x0040102001042084,
    0x840a505042428020,
    0x0000700102202920,
    0x44101c0c10800002,
    0x0040040422000000,
    0x0180020802090202,
    0x4020020811041202,
    0x000104308c042000,
    0x4140661002424400,
    0x0028012008010460,
    0x0188062102002a00,
    0x0014004840102008,
    0x0105000290400002,
    0x8001022200410400,
    0x104a041918013446,
    0x008a000082008238,
    0x04a0060008100430,
    0x0008220008820801,
    0x2508041208005010,
    0x4008080200202020,
    0x2441001013004000,
    0x0030008060407000,
    0x4008108000420800,
    0x0012021050290100,
    0x0210080482200500,
    0xcc01112048100480,
    0x0020402806500440,
    0x00048e0080580080,
    0x0040102020020080,
    0x0028010440080807,
    0x4601041108008800,
    0x8040810e04104200,
    0x901210110400088a,
    0xa003080212081050,
    0x00c1004048401004,
    0x900000a014400800,
    0x0008021040405401,
    0x4020008206002090,
    0x0004190424030100,
    0x0424008a02026250,
    0x8004088250900040,
    0x1c00430088a04200,
    0x0001020094040001,
    0x8040210020880061,
    0x2010040450442032,
    0x0800840850044001,
    0x0004040802140004,
    0x0004080a04222020,
    0x8088802110022000,
    0x1081a10416114400,
    0x0205010a24060820,
    0x0000000720411080,
    0x1008000208430400,
    0x580c026028810840,
    0x802020441020a110,
    0x12c0022401020018,
];
