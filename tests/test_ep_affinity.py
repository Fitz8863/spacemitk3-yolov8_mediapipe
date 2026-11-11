import json,tempfile,unittest
from pathlib import Path
from mediapi_hand.configuration import DEFAULTS,load_config
from mediapi_hand.ep_affinity import compare_workers


class AffinityTests(unittest.TestCase):
    def load(self,data):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config.json'
            path.write_text(json.dumps(data))
            return load_config(path)

    def test_sibling_style_config_and_source_switch(self):
        for source in ['/dev/video1','videos/example.avi']:
            config=self.load(dict(input=source,intra_threads=2,ep_affinity='10;11'))
            self.assertEqual(config['threads'],2)
            self.assertEqual(config['affinity'],'10;11')

    def test_invalid_core_requests_fail_before_loading(self):
        for value in ['10;10','7;8','10;16','10','10;;11','10;11;12','10;11x']:
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.load(dict(intra_threads=2,ep_affinity=value))

    def test_conflicting_aliases_rejected(self):
        with self.assertRaises(ValueError):
            self.load(dict(threads=2,intra_threads=1))

    def test_actual_core_verification(self):
        before={100:dict(ticks=4,starttime=1,cpu=10),101:dict(ticks=5,starttime=2,cpu=11)}
        after={100:dict(ticks=10,starttime=1,cpu=10),101:dict(ticks=12,starttime=2,cpu=11)}
        result=compare_workers(before,after,[10,11])
        self.assertTrue(result['verified'])
        self.assertEqual(result['observed_cpus'],[10,11])
        with self.assertRaises(RuntimeError):
            compare_workers(before,after,[12,13])

    def test_stale_tid_and_no_activity_do_not_pass(self):
        before={100:dict(ticks=4,starttime=1,cpu=10)}
        after={100:dict(ticks=10,starttime=99,cpu=10)}
        with self.assertRaises(RuntimeError):
            compare_workers(before,after,[10])

if __name__=='__main__':unittest.main()
