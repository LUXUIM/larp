//! More recording threads than the build has: what the layer changes in the
//! title for it, for one exact executable. The mechanism and the order are
//! in `apps/larp` `subrender.rs`.
//!
//! The title records its parallel render phases on five threads. A thread's
//! TLS block has a flag byte (1 on a recording thread) and an index byte
//! (the thread's number), and the title's per-thread data are static tables
//! addressed by the index ("by worker", five elements) or by index + flag
//! ("by slot", six: the render thread's and the five). An added thread gets
//! an index byte the build never used, far enough up that its elements of
//! every table lie behind the title's own, and every table is moved to
//! where it has that room.

/// What a table is addressed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    /// The TLS index byte plus the flag byte: six elements in the build.
    Slot,
    /// The TLS index byte: five elements in the build.
    Worker,
    /// The thread's number among the recording threads (0, 1, 2, ...).
    Thread,
    /// The number of tasks under way when a task is made.
    Rank,
    /// A render context's number (`ctx+0x12190`): twelve in the build, for
    /// the render thread's context and each recording thread's two.
    Context,
    /// A render context's queue slot (the first value at `ctx+0x12300`): a
    /// recording thread's graphics context has 0 to 4, a compute context its
    /// async ring, 5 to 10; eleven in the build.
    Queue,
}

/// What an added thread's element of a table starts as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    Zero,
    /// Every byte 0xFF: the title's initialisers set the build's elements
    /// to -1, one by one.
    Ones,
    /// The bytes of the build's last element when the recording threads are
    /// first started: until then nothing has addressed that element by
    /// itself, so it holds what the title's initialisers and its "every
    /// element" code made of each.
    Copy,
}

/// A static table of the title's with an element per recording thread.
#[derive(Debug, Clone, Copy)]
pub struct Table {
    /// Its offset in the image and its length there.
    pub rva: usize,
    pub len: usize,
    /// An element's size.
    pub stride: usize,
    /// Where in the table each row's first element lies: one row, or
    /// several the code reaches from the first one's address.
    pub rows: &'static [usize],
    pub by: By,
    pub fill: Fill,
    /// How many instructions of the build address it.
    pub sites: u32,
    /// Instructions that reach it from an address outside it.
    pub extra: &'static [u32],
    /// 32-bit displacements that reach it from a register holding the
    /// address of an object it lies in, which stays: where, and the value.
    pub fields: &'static [(u32, i32)],
    /// Offsets in an element of pointers into the element itself, which a
    /// copy of it has to have aimed at the copy.
    pub fix: &'static [usize],
}

/// Title code rewritten in place: where, and the bytes there.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub rva: usize,
    pub old: &'static [u8],
}

/// What is done for the added threads' elements after a call of the
/// title's that finishes the build's last element of an array (its rcx).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// The same call with each added element's address.
    Call,
    /// The last element's bytes copied to each added one: the title makes
    /// the elements alike and copies them itself with memcpy (viewports).
    Copy,
}

/// A call in code that builds or rewrites an array by worker or by slot
/// element by element, written out five or six times: the one on the last
/// element.
#[derive(Debug, Clone, Copy)]
pub struct Built {
    pub call: crate::mips::CallSite,
    pub stride: usize,
    pub by: By,
    pub act: Act,
    /// Where the last element of each array the code has just finished
    /// lies from the call's rcx.
    pub rows: &'static [isize],
    /// The array among `tables` the added elements are in, where the
    /// call's rcx is not its last element (a temporary the title then
    /// stores from).
    pub into: Option<usize>,
}

/// The seven viewports the title allocates for "the thread's slot, or the
/// one after it while the thread has a current viewport", all alike: the
/// added threads' are allocated after the function that makes them and
/// copied from the last after the one that refreshes them.
#[derive(Debug, Clone, Copy)]
pub struct SlotViewports {
    /// The table of their pointers among `tables`.
    pub table: usize,
    pub create: usize,
    pub refresh: usize,
    /// `xmem_new16(size) -> address`, and a viewport's size.
    pub allocate: usize,
    pub size: usize,
}

/// The queue object of async compute, which ends with an event per slot:
/// it is made longer and the added slots' events are made after its
/// constructor.
#[derive(Debug, Clone, Copy)]
pub struct AsyncQueue {
    /// `mov ecx, size` before the allocation and `mov edx, size` before the
    /// sized free.
    pub alloc: Site,
    pub free: Site,
    pub size: usize,
    /// The call of its constructor (`this`).
    pub construct: crate::mips::CallSite,
    /// The events' offset in the object (by slot) and
    /// `frame_event_create_auto() -> handle`.
    pub events_at: usize,
    pub event_create: usize,
}

/// Async compute on more recording threads than the build's: each recording
/// thread has a compute context beside its graphics one (seventeen contexts
/// for eight threads), and each compute context an async ring of its own.
#[derive(Debug, Clone, Copy)]
pub struct AsyncCompute {
    /// `mov byte [g_rdev_async_compute_enabled_q], 1`.
    pub switch: Site,
    /// The static tables by context number and by queue slot.
    pub tables: &'static [Table],
    /// `ctx_number_take(ctx)` and `ctx_number_release(ctx)`, which give and
    /// take back the number at `ctx + number_at` from a word of twelve bits:
    /// where each starts, and its first bytes.
    pub take: (usize, &'static [u8]),
    pub release: (usize, &'static [u8]),
    pub number_at: usize,
    /// A texture's state record (`tex_alloc_state_track`): a dword stamp per
    /// context number at +0x50 (twelve, up to the count word at +0x80), then
    /// from +0x84 an entry of 8 bytes per context number and subresource
    /// (`[number][count]`), then a 16-byte tail at `0x84 + 96 * count`.
    /// The instructions of its size (`lea eax, [rdi*4]` to `cmovz rbx, rdx`,
    /// count in edi, size into rbx), of the count of entries its first state
    /// is written to (`lea rdx, [r8 + r8*2]; xor r8d, r8d; shl edx, 5`, count
    /// in r8), and the five `lea r, [r + r*2]; shl r32, 5` that place its tail.
    pub record_size: Site,
    pub record_fill: Site,
    pub record_tail: [Site; 5],
    /// The six instructions that address a record's stamp by the number, in
    /// this order: in the function that stamps the records of two lists for
    /// a number (title+0x15331D0) the two stores of edx (record r10, then r8;
    /// number rax); in `gctx_record_first_use` the load into ebx and
    /// the store of esi (record r13, number rbp); in
    /// `gctx_worker_xrec_get_or_alloc` the load into r13d and the store of
    /// ebp (record r14, number r15).
    pub stamps: [Site; 6],
    /// `mov byte [async_ring_pool], 0x3F`: six rings, numbered from 5.
    pub ring_pool: Site,
    /// `cmp ecx, 10` in the map from a queue slot to its timestamp heap:
    /// slots 1 to 10 have none of their own, 11 and up a fixed one.
    pub ring_timestamps: Site,
    /// In the async queue: the pointer to a block per ring, a block's size,
    /// the count of rings, and the blocks the build has.
    pub ring_blocks_at: usize,
    pub ring_block: usize,
    pub ring_count_at: usize,
    pub rings: usize,
    /// `xmem_new16(size) -> address`.
    pub allocate: usize,
}

/// The particle manager's three arrays by worker, which lie inside the
/// object: the object is made longer and the arrays are used at its end.
#[derive(Debug, Clone, Copy)]
pub struct Particles {
    /// `mov ecx, size` before the allocation and `mov edx, size` before the
    /// sized free.
    pub alloc: Site,
    pub free: Site,
    pub size: usize,
    /// The constructor (`this`), which fills the arrays where the build has
    /// them.
    pub constructor: usize,
    /// Each array's offset in the object, its element's size and the byte
    /// its elements are filled with.
    pub arrays: [(usize, usize, u8); 3],
    /// The 32-bit displacements that address an array: offset in the image,
    /// and which array.
    pub uses: &'static [(usize, usize)],
}

#[derive(Debug, Clone, Copy)]
pub struct Subrender {
    pub tables: &'static [Table],
    /// The table of wait semaphores among `tables`, and
    /// `frame_sema_create(initial) -> handle`.
    pub wait_semaphores: usize,
    pub semaphore_create: usize,
    /// Functions that change every slot when called off a recording thread
    /// (`larp_loader` `replay`), each with 0 (it is run again for an
    /// added slot) or the dirty bits it sets in every slot while it stores
    /// to the first only (they are set in the added slots' words). And the
    /// table of the dirty words among `tables`: three rows of a word per
    /// slot.
    pub replay: &'static [(usize, u32)],
    pub dirty_words: usize,
    /// `frame_run_render_phases(list)`: its first call makes the recording
    /// threads.
    pub run_phases: usize,
    /// `mov [count], 5`: the immediate is the instruction's last four bytes.
    pub count: Site,
    /// In `frame_subrender_worker_main`, `mov byte [rax + flag], 1` with the
    /// thread's number in sil and its TLS block in rax; rsi is not read
    /// again.
    pub index_store: Site,
    /// In `frame_worker_tagged_wait_q`, `movzx r10d, byte [rax + index]`:
    /// r10 becomes the waiter's tag (less one) and its semaphore's number.
    pub tag_index: Site,
    /// `cmp reg, 4`: the highest rank that has a page reservation.
    pub rank_bounds: [Site; 3],
    pub async_compute: AsyncCompute,
    pub async_queue: AsyncQueue,
    /// `mov byte [mask], 0x1F`: a bit for each recording thread's context,
    /// which takes its "queue slot" (`ctx+0x12300`) from this mask when it
    /// is made; a context without one indexes with -1. The mask is a byte,
    /// so the recording threads are eight at most.
    pub context_slots: Site,
    /// A texture's state record has two pointers per queue slot, five of
    /// each (`first_use_rec` at +0, `worker_xrec` at +0x28): the six
    /// instructions that address them by the slot, in this order: in
    /// `gctx_record_first_use` the load of the first into r12, its store
    /// from r12 and the clearing of the second (record r13, slot rdi); in
    /// `gctx_worker_xrec_get_or_alloc` the load of the second into rbx, its
    /// store from rbx and the clearing of the first (record r14, slot r12).
    pub track_slots: [Site; 6],
    /// The local lights' shadow maps keep a view of each depth target for
    /// each of five recording threads (`[12 rows][5]` of {views, count}, 16
    /// bytes each, by the index byte): the two places in
    /// `rtgt_shadow_zcm_copy_map_q` that take this thread's view, `mov rax,
    /// [rax + rdx]` (rax 16 times the index byte, rdx the row) and the load
    /// of view rcx into r12 at the first, into r15 at the second.
    pub shadow_views: [Site; 2],
    /// In `tex_alloc_state_track`, the call that clears a record just
    /// allocated (rcx).
    pub track_made: crate::mips::CallSite,
    pub built: &'static [Built],
    pub slot_viewports: SlotViewports,
    /// Sizes of objects that end, or are made to end, with an array by
    /// worker (`mov ecx, size` at the allocation, `mov edx, size` at the
    /// sized free), and the size that holds the added elements.
    pub grown: &'static [(Site, u32)],
    /// A function that sets every element of a table (its number in
    /// `tables`) to -1, the build's five by name: the layer does it for the
    /// added ones after it.
    pub reset: (usize, usize),
    pub particles: Particles,
    /// Offsets of the flag and the index bytes in the TLS block.
    pub flag_at: usize,
    pub index_at: usize,
    /// The index bytes of the threads that can be added, in order.
    pub added: &'static [u8],
}

use crate::mips::CallSite;

include!("subrender_table.rs");

/// The static tables by context number (all of them start zeroed, and only
/// code that reads the number addresses them, at offset 0), and the one by
/// queue slot that async compute's rings use (every slot set to -1 at the
/// device's start). The counts are those `larp_loader::move_data` finds in
/// this build.
pub(crate) const CONTEXT_TABLES: &[Table] = &[
    // Immediate-mode draws: primitive, buffer offset, vertex count, write
    // pointers (24-, 36- and 48-byte vertices).
    Table { rva: 0x9AB_3B80, len: 0x30, stride: 4, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 92, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x9AB_3BB0, len: 0x30, stride: 4, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 81, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x9AB_3BE0, len: 0x30, stride: 4, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 80, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x9AB_3C10, len: 0x60, stride: 8, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 78, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x91A_C980, len: 0x60, stride: 8, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 8, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x918_8C70, len: 0x60, stride: 8, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 3, extra: &[], fields: &[], fix: &[] },
    // Constants a context last bound: their key, 128 and 480 bytes.
    Table { rva: 0x75E_8F34, len: 0x30, stride: 4, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 5, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x75E_8F80, len: 0x600, stride: 128, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 5, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x75E_9580, len: 0x1680, stride: 480, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 5, extra: &[], fields: &[], fix: &[] },
    // An object and a function per context, released together.
    Table { rva: 0x75E_7EC0, len: 0x60, stride: 8, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] },
    Table { rva: 0x75E_7F20, len: 0x60, stride: 8, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] },
    // A stack of 80-byte entries per context, its depth at +640.
    Table { rva: 0x766_3CF0, len: 0x1E60, stride: 648, rows: &[0x0], by: By::Context, fill: Fill::Zero, sites: 2, extra: &[], fields: &[], fix: &[] },
    // A qword per queue slot that an async ring's submissions point at.
    Table { rva: 0x75D_F050, len: 0x58, stride: 8, rows: &[0x0], by: By::Queue, fill: Fill::Ones, sites: 13, extra: &[], fields: &[], fix: &[] },
];

pub(crate) const SUBRENDER: Subrender = Subrender {
    tables: TABLES,
    wait_semaphores: SEMAPHORE_TABLE,
    semaphore_create: 0x166_2430,
    replay: REPLAY,
    dirty_words: DIRTY_TABLE,
    run_phases: 0x43C_38A0,
    count: Site { rva: 0x43C_38DC, old: &[0xC7, 0x05, 0x7A, 0x9D, 0x87, 0x05, 0x05, 0x00, 0x00, 0x00] },
    index_store: Site { rva: 0x43C_41DB, old: &[0xC6, 0x80, 0x10, 0x11, 0x00, 0x00, 0x01] },
    tag_index: Site { rva: 0x3_7A5D, old: &[0x44, 0x0F, 0xB6, 0x90, 0x94, 0x12, 0x00, 0x00] },
    rank_bounds: [
        Site { rva: 0x55C_C060, old: &[0x41, 0x83, 0xF9, 0x04] },
        Site { rva: 0x55C_C066, old: &[0x41, 0x83, 0xFA, 0x04] },
        Site { rva: 0x4DE_B657, old: &[0x48, 0x83, 0xF8, 0x04] },
    ],
    async_compute: AsyncCompute {
        switch: Site { rva: 0x19F_4F78, old: &[0xC6, 0x05, 0xDA, 0xE9, 0xF4, 0x08, 0x01] },
        tables: CONTEXT_TABLES,
        take: (0x5EB_21B0, &[0x66, 0x8B, 0x15, 0x01, 0x5D, 0x73, 0x01]),
        release: (0x247_51C0, &[0x8A, 0x81, 0x90, 0x21, 0x01, 0x00]),
        number_at: 0x1_2190,
        record_size: Site {
            rva: 0x48_D845,
            old: &[
                0x8D, 0x04, 0xBD, 0x00, 0x00, 0x00, 0x00, // lea eax, [rdi*4]
                0x8D, 0x04, 0x40, // lea eax, [rax + rax*2]
                0x48, 0x8D, 0x14, 0xC5, 0x84, 0x00, 0x00, 0x00, // lea rdx, [rax*8 + 0x84]
                0x48, 0x8D, 0x04, 0xC5, 0x87, 0x00, 0x00, 0x00, // lea rax, [rax*8 + 0x87]
                0x48, 0x21, 0xC3, // and rbx, rax
                0x48, 0x83, 0xCB, 0x10, // or rbx, 0x10
                0x40, 0xF6, 0xC6, 0x60, // test sil, 0x60
                0x48, 0x0F, 0x44, 0xDA, // cmovz rbx, rdx
            ],
        },
        record_fill: Site { rva: 0x48_D9B4, old: &[0x4B, 0x8D, 0x14, 0x40, 0x45, 0x31, 0xC0, 0xC1, 0xE2, 0x05] },
        record_tail: [
            Site { rva: 0x16_4EA3, old: &[0x48, 0x8D, 0x14, 0x52, 0xC1, 0xE2, 0x05] },
            Site { rva: 0x193_E0A5, old: &[0x48, 0x8D, 0x0C, 0x49, 0xC1, 0xE1, 0x05] },
            Site { rva: 0x193_E0DA, old: &[0x48, 0x8D, 0x0C, 0x49, 0xC1, 0xE1, 0x05] },
            Site { rva: 0x50A_62BA, old: &[0x48, 0x8D, 0x0C, 0x49, 0xC1, 0xE1, 0x05] },
            Site { rva: 0x50A_6468, old: &[0x48, 0x8D, 0x0C, 0x49, 0xC1, 0xE1, 0x05] },
        ],
        stamps: [
            Site { rva: 0x153_31EE, old: &[0x41, 0x89, 0x54, 0x82, 0x50] },
            Site { rva: 0x153_3215, old: &[0x41, 0x89, 0x54, 0x80, 0x50] },
            Site { rva: 0x4DB_D748, old: &[0x41, 0x8B, 0x5C, 0xAD, 0x50] },
            Site { rva: 0x4DB_D7F2, old: &[0x41, 0x89, 0x74, 0xAD, 0x50] },
            Site { rva: 0x4DB_E4EA, old: &[0x47, 0x8B, 0x6C, 0xBE, 0x50] },
            Site { rva: 0x4DB_E584, old: &[0x43, 0x89, 0x6C, 0xBE, 0x50] },
        ],
        ring_pool: Site { rva: 0x247_1140, old: &[0xC6, 0x05, 0xCE, 0x6A, 0x17, 0x05, 0x3F] },
        ring_timestamps: Site { rva: 0x4E8_A3EF, old: &[0x83, 0xF9, 0x0A] },
        ring_blocks_at: 0x18,
        ring_block: 0x210,
        ring_count_at: 0x24,
        rings: 6,
        allocate: 0x4F9_7130,
    },
    context_slots: Site { rva: 0x247_0CE4, old: &[0xC6, 0x05, 0x91, 0xCE, 0x16, 0x05, 0x1F] },
    track_slots: [
        Site { rva: 0x4DB_D74D, old: &[0x4D, 0x8B, 0x64, 0xFD, 0x00] },
        Site { rva: 0x4DB_D7E0, old: &[0x4D, 0x89, 0x64, 0xFD, 0x00] },
        Site { rva: 0x4DB_D7E9, old: &[0x49, 0xC7, 0x44, 0xFD, 0x28, 0x00, 0x00, 0x00, 0x00] },
        Site { rva: 0x4DB_E4EF, old: &[0x4B, 0x8B, 0x5C, 0xE6, 0x28] },
        Site { rva: 0x4DB_E572, old: &[0x4B, 0x89, 0x5C, 0xE6, 0x28] },
        Site { rva: 0x4DB_E57C, old: &[0x4B, 0xC7, 0x04, 0xE6, 0x00, 0x00, 0x00, 0x00] },
    ],
    shadow_views: [
        Site { rva: 0x106_4B45, old: &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x24, 0xC8] },
        Site { rva: 0x106_5347, old: &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x3C, 0xC8] },
    ],
    track_made: CallSite { rva: 0x48_D881, bytes: [0xE8, 0xFA, 0x2C, 0xAB, 0x05] },
    async_queue: AsyncQueue {
        alloc: Site { rva: 0x247_89AC, old: &[0xB9, 0x60, 0x08, 0x00, 0x00] },
        free: Site { rva: 0x248_B607, old: &[0xBA, 0x60, 0x08, 0x00, 0x00] },
        size: 0x860,
        construct: CallSite { rva: 0x247_89C8, bytes: [0xE8, 0xA3, 0x1C, 0x00, 0x00] },
        events_at: 0x830,
        event_create: 0x19E_CD00,
    },
    built: &[
        // `frame_viewport_ctor_q` on element 4 of a static array of
        // viewports by worker: a static initialiser's, and three a function
        // builds at its first call on the thread that makes it.
        Built { call: CallSite { rva: 0x325_219D, bytes: [0xE8, 0xFE, 0xF5, 0xF7, 0x01] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x32B_2E09, bytes: [0xE8, 0x92, 0xE9, 0xF1, 0x01] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x32B_439B, bytes: [0xE8, 0x00, 0xD4, 0xF1, 0x01] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x106_5E98, bytes: [0xE8, 0x03, 0xB9, 0x16, 0x04] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x354_C846, bytes: [0xE8, 0x55, 0x4F, 0xC8, 0x01] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        // The last write to element 4 where two of them are rewritten at
        // every call of their user.
        Built { call: CallSite { rva: 0x106_5707, bytes: [0xE8, 0x54, 0xAE, 0xED, 0x04] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x1D_C3DE, bytes: [0xE8, 0x5D, 0x57, 0xFF, 0x04] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        // The render-phase objects' viewports by worker (post effects,
        // alpha, mirror, and the G-buffer's three arrays): element 4 in the
        // constructor, and in the method that rewrites all of them every
        // frame, where its last call sits on the second array's element.
        Built { call: CallSite { rva: 0x5D4_48D7, bytes: [0xE8, 0xC4, 0xCE, 0x48, 0xFF] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x32B_5CB1, bytes: [0xE8, 0xEA, 0xBA, 0xF1, 0x01] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x1D1_8650, bytes: [0xE8, 0x0B, 0x7F, 0x22, 0x04] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x5C0_C668, bytes: [0xE8, 0x33, 0x51, 0x5C, 0xFF] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x5C0_C6A4, bytes: [0xE8, 0xF7, 0x50, 0x5C, 0xFF] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x5C0_C6E0, bytes: [0xE8, 0xBB, 0x50, 0x5C, 0xFF] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x200_EC63, bytes: [0xE8, 0xE8, 0x6B, 0x34, 0x03] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x557_74CC, bytes: [0xE8, 0x7F, 0xE3, 0xDD, 0xFF] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0xCD_FE4D, bytes: [0xE8, 0x0E, 0x07, 0x26, 0x05] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[0], into: None },
        Built { call: CallSite { rva: 0x65_4996, bytes: [0xE8, 0xA5, 0xD1, 0xB7, 0x04] }, stride: 0x730, by: By::Worker, act: Act::Copy, rows: &[-0x23F0, 0, 0x23F0], into: None },
        // `desc_view_pool_alloc_thunk(&handle)` for slot 5's staging
        // descriptor: the handle comes back in a temporary.
        Built { call: CallSite { rva: 0x247_92E5, bytes: [0xE8, 0x76, 0x4B, 0xBF, 0xFD] }, stride: 8, by: By::Slot, act: Act::Call, rows: &[0], into: Some(STAGING_TABLE) },
    ],
    slot_viewports: SlotViewports { table: VIEWPORT_POINTERS_TABLE, create: 0x580_45B0, refresh: 0x249_3310, allocate: 0x4F9_7130, size: 0x730 },
    // The four render-phase objects, as long as index byte 25 needs.
    grown: &[
        (Site { rva: 0x1D8_86E7, old: &[0xB9, 0x90, 0x2B, 0x00, 0x00] }, 0xC260),
        (Site { rva: 0x32B_0B04, old: &[0xBA, 0x90, 0x2B, 0x00, 0x00] }, 0xC260),
        (Site { rva: 0x1D8_8669, old: &[0xB9, 0xE0, 0x2B, 0x00, 0x00] }, 0xC2A0),
        (Site { rva: 0x32B_9E34, old: &[0xBA, 0xE0, 0x2B, 0x00, 0x00] }, 0xC2A0),
        (Site { rva: 0x1D8_85FF, old: &[0xB9, 0x60, 0x99, 0x00, 0x00] }, 0xC290),
        (Site { rva: 0x329_B604, old: &[0xBA, 0x60, 0x99, 0x00, 0x00] }, 0xC290),
        (Site { rva: 0x1D8_81A5, old: &[0xB9, 0xC0, 0x73, 0x00, 0x00] }, 0x1_1510),
        (Site { rva: 0x329_6154, old: &[0xBA, 0xC0, 0x73, 0x00, 0x00] }, 0x1_1510),
    ],
    reset: (0x51_1AF0, RESET_TABLE),
    particles: Particles {
        alloc: Site { rva: 0x15E_08D1, old: &[0xB9, 0xB0, 0xB7, 0x02, 0x00] },
        free: Site { rva: 0x4AD_E444, old: &[0xBA, 0xB0, 0xB7, 0x02, 0x00] },
        size: 0x2_B7B0,
        constructor: 0x58A_4210,
        arrays: [(0x2_95E8, 4, 0xFF), (0x2_95FC, 4, 0xFF), (0x2_9610, 1, 0)],
        uses: PARTICLE_USES,
    },
    flag_at: 0x1110,
    index_at: 0x1294,
    // Far enough up that an added thread's element lies behind everything
    // of the build's in the arrays that have rows or fields behind them
    // (the dirty words' three rows of six; a phase object's viewports with
    // its other fields after them), and five in a row because rows of five
    // and of six lie back to back: two index bytes 5, 6, 7, 10, 12 or 14
    // apart would share an element.
    added: &[21, 22, 23, 24, 25],
};
