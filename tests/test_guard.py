import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from vollm.guard import require_gpu_job


class GPUJobGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.uuid='GPU-2d781693-cada-e5d2-7975-a46d14ee8c2c'
        self.deadline=time.time()+60
        self.status={'state':'experiment','deadline_unix':self.deadline,'gpu_uuid':self.uuid}
        self.lease={'deadline_unix':self.deadline,'gpu_uuid':self.uuid}

    def check(self,visible=None):
        (self.root/'status.json').write_text(json.dumps(self.status))
        (self.root/'lease.json').write_text(json.dumps(self.lease))
        with patch('vollm.guard.Path',return_value=self.root/'status.json'), \
             patch('vollm.guard.subprocess.check_output',return_value=(visible or self.uuid)+'\n'):
            require_gpu_job()

    def test_explicit_leased_gpu_is_supported(self):self.check()

    def test_wrong_visible_device_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'expose the leased GPU'):
            self.check('GPU-48bfce1e-ea20-abcf-5b31-6c1444d06380')

    def test_status_from_different_lease_is_rejected(self):
        self.lease['deadline_unix']+=1
        with self.assertRaisesRegex(RuntimeError,'does not match'):self.check()

    def test_expired_window_is_rejected(self):
        self.status['deadline_unix']=time.time()-1
        with self.assertRaisesRegex(RuntimeError,'expired'):self.check()


if __name__=='__main__':unittest.main()
