// Refine only the draft output projection, retaining the Q4_0 wire format.
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stddef.h>

void fit_head(size_t blocks,const float *x,uint8_t *out) {
#pragma omp parallel for schedule(static)
    for(size_t i=0;i<blocks;i++){
        const float *v=x+32*i;
        uint8_t *p=out+18*i;
        _Float16 scale;
        memcpy(&scale,p,2);
        if(scale==0)continue;
        float best=0;
        for(int k=0;k<32;k++){
            int code=((p[2+k%16]>>(4*(k/16)))&15)-8;
            float e=code*(float)scale-v[k];
            best+=e*e;
        }
        // Try either sign of the asymmetric [-8,7] codebook and
        // multiple clipping points. Round scales before scoring.
        const float initial=scale;
        for(int sign=-1;sign<=1;sign+=2)for(int h=7;h<=9;h++){
            float d=sign*initial*(h/8.f);
            for(int iter=0;iter<4;iter++){
                float dot=0,norm=0;
                int code[32];
#pragma omp simd reduction(+:dot,norm)
                for(int k=0;k<32;k++){
                    float c=fmaxf(-8,fminf(7,nearbyintf(v[k]/d)));
                    code[k]=(int)c;
                    dot+=c*v[k]; norm+=c*c;
                }
                if(!norm)break;
                _Float16 stored=(_Float16)(dot/norm);
                if(!stored)break;
                float error=0;
                for(int k=0;k<32;k++){
                    float e=code[k]*(float)stored-v[k];
                    error+=e*e;
                }
                if(error<best){
                    best=error;
                    memcpy(p,&stored,2);
                    for(int k=0;k<16;k++)p[2+k]=(code[k]+8)|((code[k+16]+8)<<4);
                }
                if(d==(float)stored)break;
                d=stored;
            }
        }
    }
}
