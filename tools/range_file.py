"""Seekable HTTP Range reader using the configured local proxy exclusively."""
import io,re,time
from collections import OrderedDict
from download_assets import session

class ProxyRangeFile(io.RawIOBase):
    def __init__(self,url,size,*,http_session=None):
        super().__init__();self.url=url;self.size=size;self.position=0
        self.http=http_session or session();self.bytes_received=0;self.requests=0;self.cache=OrderedDict()
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=io.SEEK_SET):
        pos=offset if whence==io.SEEK_SET else self.position+offset if whence==io.SEEK_CUR else self.size+offset if whence==io.SEEK_END else -1
        if pos<0:raise ValueError('Invalid seek')
        self.position=pos;return pos
    def read(self,n=-1):
        if self.closed:raise ValueError('I/O on closed file')
        if n is None or n<0:raise ValueError('Whole-file reads are disabled; request explicit byte ranges')
        n=min(n,max(0,self.size-self.position))
        if not n:return b''
        start=self.position;end=start+n-1;key=(start,end)
        if key in self.cache:
            data=self.cache[key];self.cache.move_to_end(key)
        else:
            data=None
            for attempt in range(3):
                try:
                    with self.http.get(self.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
                        if r.status_code in (401,403):raise PermissionError('Dataset authorization is required; mirror endpoints also need approval')
                        r.raise_for_status()
                        if r.status_code!=206:raise ValueError('Server ignored Range; refusing a full-shard transfer')
                        if r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise ValueError('Mismatched Content-Range')
                        chunks=[];received=0
                        for chunk in r.iter_content(1024*1024):
                            received+=len(chunk)
                            if received>n:raise ValueError('Response exceeded requested range')
                            chunks.append(chunk)
                        data=b''.join(chunks)
                        if len(data)!=n:raise IOError('Truncated range')
                        self.bytes_received+=len(data);self.requests+=1
                    break
                except (PermissionError,ValueError):raise
                except Exception:
                    if attempt==2:raise
                    time.sleep(attempt+1)
            if n<=1024*1024:
                self.cache[key]=data
                while sum(len(v) for v in self.cache.values())>4*1024*1024:self.cache.popitem(last=False)
        self.position=end+1;return data
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
