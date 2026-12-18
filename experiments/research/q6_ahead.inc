        // Reordered Q6 only. Hint one superblock ahead without keeping
        // a second decoded tile live in registers. Pitch is in bytes,
        // horizontal coordinates are in uint32_t elements.
        if (ib+1 < s.bpr && !s.aos) {
            using namespace sycl::ext::intel::esimd;
            constexpr auto hints=properties{cache_hint_L1<cache_hint::cached>,cache_hint_L2<cache_hint::cached>};
            const unsigned low=s.bpr*QL.size, high=s.bpr*QH.size;
            const auto *ql=reinterpret_cast<const uint32_t*>(s.x);
            const auto *qh=reinterpret_cast<const uint32_t*>(s.x+size_t(s.nblocks)*QH.pre);
            prefetch_2d<uint32_t,16,16>(ql,low-1,s.M-1,low-1,32*(ib+1),s.m0,hints);
            prefetch_2d<uint32_t,16,16>(ql,low-1,s.M-1,low-1,32*(ib+1)+16,s.m0,hints);
            prefetch_2d<uint32_t,16,16>(qh,high-1,s.M-1,high-1,16*(ib+1),s.m0,hints);
        }
