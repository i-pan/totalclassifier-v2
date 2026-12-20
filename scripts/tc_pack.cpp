// One decoder per worker. Inventory guarantees little-endian uint8 NIfTI-1.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" {
void* libdeflate_alloc_decompressor();
int libdeflate_gzip_decompress(void*,const void*,size_t,void*,size_t,size_t*);
int add_mask(const char* src,size_t size,int x,int y,int z,int label,uint8_t* dest,int capacity,uint8_t* presence) {
    static auto decoder=libdeflate_alloc_decompressor();
    static std::vector<uint8_t> bytes;
    size_t n=size_t(x)*y*z;
    bytes.resize(n+352);
    if(!decoder || libdeflate_gzip_decompress(decoder,src,size,bytes.data(),bytes.size(),nullptr)) return -1;
    auto h=bytes.data();
    float offset;
    memcpy(&offset,h+108,4);
    auto field=[h](int k){return h[k]+256*h[k+1];};
    if(offset!=352 || field(42)!=x || field(44)!=y || field(46)!=z || field(70)!=2) return -2;
    auto p=h+352;
    static const uint8_t zeros[256]={};
    int depth=0;
    for(size_t i=0;i<n;i+=256){
        auto len=std::min(size_t(256),n-i);
        if(!memcmp(p+i,zeros,len)) continue;
        for(size_t j=i;j<i+len;j++) if(p[j]==1){
            size_t k=0;
            while(k<size_t(capacity) && dest[k*n+j]) ++k;
            if(k==size_t(capacity)) return -3;
            dest[k*n+j]=label;
            depth=std::max(depth,int(k)+1);
            presence[j%x]=presence[x+(j/x)%y]=presence[x+y+j/(x*y)]=1;
        }
    }
    return depth;
}
}
