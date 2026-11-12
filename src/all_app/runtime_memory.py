"""Process-local huge pages for resident private memory; device/shared maps excluded."""
import ctypes as C
from pathlib import Path
import os


def private_huge_ranges(maps, huge_bytes):
    """Return complete aligned huge-page ranges from private anonymous mappings."""
    for line in maps.splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)<5 or fields[1]!='rw-p' or fields[4]!='0':
            continue
        name=fields[5] if len(fields)>5 else ''
        if name not in ('','[heap]'):
            continue
        low,high=(int(value,16) for value in fields[0].split('-'))
        low=(low+huge_bytes-1)//huge_bytes*huge_bytes
        high=high//huge_bytes*huge_bytes
        if high>low:
            yield low,high


def advise_large_pages(max_bytes=512*1024*1024):
    """Advise/collapse only densely resident memory owned by this process.

    This changes page backing, not values or affinity. Unsupported advice is
    reported and leaves normal pages usable; no global kernel policy is changed.
    """
    report={'eligible_bytes':0,'collapsed_bytes':0,'regions':0,'errors':{},
            'anon_huge_kb_before':0,'anon_huge_kb_after':0,'scope':'private process memory'}
    try:
        page=os.sysconf('SC_PAGE_SIZE')
        huge=int(Path('/sys/kernel/mm/transparent_hugepage/hpage_pmd_size').read_text())
        if huge<page or huge%page:
            raise ValueError('Invalid huge-page size')
        def huge_kb():
            return sum(int(line.split()[1]) for line in Path('/proc/self/smaps').read_text().splitlines()
                       if line.startswith('AnonHugePages:'))
        report['anon_huge_kb_before']=huge_kb()
        maps=Path('/proc/self/maps').read_text()
        libc=C.CDLL(None,use_errno=True)
        libc.madvise.argtypes=[C.c_void_p,C.c_size_t,C.c_int];libc.madvise.restype=C.c_int
        libc.mincore.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p];libc.mincore.restype=C.c_int
        pages=huge//page
        residency=(C.c_ubyte*pages)()
        for low,high in private_huge_ranges(maps,huge):
            for address in range(low,high,huge):
                if report['eligible_bytes']+huge>max_bytes:
                    break
                if libc.mincore(C.c_void_p(address),huge,residency):
                    continue
                # Avoid faulting in empty mimalloc arena/stack reservations.
                if sum(value&1 for value in residency)<pages*.90:
                    continue
                report['eligible_bytes']+=huge;report['regions']+=1
                libc.madvise(C.c_void_p(address),huge,14)  # MADV_HUGEPAGE
                if libc.madvise(C.c_void_p(address),huge,25)==0:  # MADV_COLLAPSE
                    report['collapsed_bytes']+=huge
                else:
                    error=str(C.get_errno());report['errors'][error]=report['errors'].get(error,0)+1
            if report['eligible_bytes']+huge>max_bytes:
                break
        report['anon_huge_kb_after']=huge_kb()
    except (OSError,ValueError,AttributeError) as error:
        report['unsupported']=str(error)
    return report
