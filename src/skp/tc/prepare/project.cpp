// Project a single inventoried NIfTI-1 uint8 mask onto each native axis.
// Bit 0 records any nonzero voxel. Bit 1 records value 1 specifically.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" {
void* libdeflate_alloc_decompressor();
int libdeflate_gzip_decompress(void*,const void*,size_t,void*,size_t,size_t*);
}
template<typename T> T field(const uint8_t* p){T x;std::memcpy(&x,p,sizeof(x));return x;}
extern "C" int project(const char* raw, size_t len,int x,int y,int z,
                       uint8_t* out){
    static thread_local auto decoder=libdeflate_alloc_decompressor();
    static thread_local std::vector<uint8_t> buf;
    static const uint8_t zero[256]={};
    const size_t n=size_t(x)*y*z;
    buf.resize(n+65536);
    size_t actual=0;
    if(!decoder || libdeflate_gzip_decompress(decoder,raw,len,buf.data(),buf.size(),&actual)) return 1;
    if(actual<n+352 || field<int>(buf.data())!=348 || field<short>(&buf[70])!=2 ||
       field<short>(&buf[42])!=x || field<short>(&buf[44])!=y || field<short>(&buf[46])!=z ||
       field<float>(&buf[108])!=float(actual-n)) return 2;
    const auto p=buf.data()+actual-n;
    for(size_t i=0;i<n;i+=256){
        size_t end=std::min(i+256,n);
        if(!std::memcmp(p+i,zero,end-i))continue;
        for(size_t k=i;k<end;++k){
            if(!p[k])continue;
            uint8_t flag=p[k]==1?3:1;
            out[k%x]|=flag;
            out[x+(k/x)%y]|=flag;
            out[x+y+k/(x*y)]|=flag;
        }
    }
    return 0; // Entire mask bytes and projection table verified by the Python caller.
}
