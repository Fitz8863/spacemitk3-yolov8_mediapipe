import unittest
from all_app.runtime_memory import private_huge_ranges

class MemoryRangesTests(unittest.TestCase):
    def test_only_complete_private_anonymous_pages_are_advised(self):
        maps='''00001000-00601000 rw-p 00000000 00:00 0
00800000-00c00000 rw-p 00000000 00:00 0 [heap]
01000000-01400000 rw-s 00000000 00:00 0
01800000-01c00000 rw-p 00000000 00:01 12 /dev/tcm
02000000-02400000 rw-p 00000000 00:00 0 [stack]
02800000-02c00000 r--p 00000000 00:00 0
03000000-03400000 rw-p 00000000 08:03 42 /models/file.onnx
03800000-03801000 rw-p 00000000 00:00 0'''
        self.assertEqual(list(private_huge_ranges(maps,2*1024*1024)),[(0x200000,0x600000),(0x800000,0xc00000)])

    def test_mapping_smaller_than_one_aligned_huge_page_is_skipped(self):
        self.assertEqual(list(private_huge_ranges('1000-200000 rw-p 0 00:00 0',0x200000)),[])

class MemoryConfigurationTests(unittest.TestCase):
    def test_non_boolean_large_page_flag_is_rejected(self):
        import json,tempfile
        from pathlib import Path
        from all_app.configuration import ROOT,load
        config=json.loads((ROOT/'config.json').read_text())
        config['pipeline']['hugepages']='yes'
        with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as target:
            json.dump(config,target);target.flush()
            with self.assertRaisesRegex(ValueError,'hugepages'):
                load(target.name)

if __name__=='__main__':unittest.main()
