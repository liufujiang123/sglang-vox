import io,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from range_file import ProxyRangeFile
from vollm.metrics import summarize
from make_traces import make_trace

class Response:
    def __init__(self,status,data,headers):self.status_code=status;self.data=data;self.headers=headers
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def raise_for_status(self):
        if self.status_code>=400:raise RuntimeError('HTTP error')
    def iter_content(self,n):yield self.data
class HTTP:
    def __init__(self,mode='ok'):self.mode=mode;self.data=bytes(range(100))
    def get(self,url,headers,**kwargs):
        a,b=map(int,headers['Range'][6:].split('-'))
        if self.mode=='ignore':return Response(200,self.data,{})
        if self.mode=='gated':return Response(403,b'',{})
        return Response(206,self.data[a:b+1],{'Content-Range':f'bytes {a}-{b}/100'})

class BoundaryTests(unittest.TestCase):
    def test_ranged_seek_and_cache(self):
        f=ProxyRangeFile('test',100,http_session=HTTP());self.assertEqual(f.read(10),bytes(range(10)))
        f.seek(-5,io.SEEK_END);self.assertEqual(f.read(20),bytes(range(95,100)));self.assertEqual(f.read(1),b'')
        f.seek(0);f.read(10);self.assertEqual(f.requests,2);self.assertEqual(f.bytes_received,15)
    def test_no_full_file_fallback(self):
        with self.assertRaises(ValueError):ProxyRangeFile('test',100,http_session=HTTP('ignore')).read(10)
        with self.assertRaises(PermissionError):ProxyRangeFile('test',100,http_session=HTTP('gated')).read(10)
    def test_trace_reproducible_and_poisson_count(self):
        a=make_trace(8,50,42,['a','b']);self.assertEqual(a,make_trace(8,50,42,['a','b']))
        self.assertTrue(300<len(a)<500);self.assertTrue(all(x['arrival_ms']<50000 for x in a))
    def test_metrics_count_real_intervals(self):
        es=[{'type':'arrival','rid':'r','time_ms':0},{'type':'speech','rid':'r','time_ms':100,'arrival_ms':0,'unit_count':10},{'type':'speech','rid':'r','time_ms':500,'arrival_ms':0,'unit_count':8},{'type':'done','rid':'r','time_ms':600}]
        m=summarize(es);self.assertEqual(m['mean_response_ms'],100);self.assertEqual(m['violation_fraction'],1);self.assertEqual(m['mean_violation_ms'],67);self.assertEqual(m['speech_emission_goodput_per_second'],0)
    def test_incomplete_runs_rejected(self):
        with self.assertRaises(ValueError):summarize([{'type':'arrival','rid':'r','time_ms':0}])
if __name__=='__main__':unittest.main()
