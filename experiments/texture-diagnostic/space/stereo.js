function mlp(x,m){
 let z=m.offset
 for(let j=0;j<m.bias.length;j++){
  let s=m.bias[j]
  for(let k=0;k<x.length;k++)s+=(x[k]-m.mean[k])/m.scale[k]*m.weights[k][j]
  z+=m.out[j]*Math.tanh(s)
 }
 return z
}
function match(a,b,w,h,dir,D){
 const n=w*h, best=new Float64Array(n).fill(Infinity), second=best.slice(), d=new Uint8Array(n)
 const p=w+5, sum=new Float64Array(p*(h+5))
 for(let k=0;k<=D;k++){
  for(let y=0;y<h+4;y++){
   let acc=0,row=Math.max(0,Math.min(y-2,h-1))*w
   for(let x=0;x<w+4;x++){
    let u=Math.max(0,Math.min(x-2,w-1))
    acc+=Math.abs(a[row+u]-b[row+(u-dir*k+w)%w])
    sum[(y+1)*p+x+1]=acc+sum[y*p+x+1]
   }
  }
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   let j=y*p+x,i=y*w+x,c=(sum[j+5*p+5]-sum[j+5*p]-sum[j+5]+sum[j])/25
   if(c<best[i]){second[i]=best[i];best[i]=c;d[i]=k}
   else if(c<second[i])second[i]=c
  }
 }
 return {d,g:second.map((v,i)=>v-best[i])}
}
function infer(a,b,w,h,D=72){
 const L=match(a,b,w,h,1,D),R=match(b,a,w,h,-1,D),border=D+2
 const score=new Float32Array(w*h).fill(-1)
 for(let y=0;y<h;y++)for(let x=border;x<w-border;x++){
  const i=y*w+x,d=L.d[i],j=i-d,diff=Math.abs(d-R.d[j])
  if(!d||diff>1||!L.g[i])continue
  let f=[Math.log1p(L.g[i]),Math.log1p(R.g[j]),diff,Math.abs(a[i]-a[i-4]),Math.abs(a[i]-a[i-1])]
  f.push(mlp(f,nets[0]))
  for(let r of [1,3,6]){
   let count=0
   for(let v=Math.max(0,y-r);v<=Math.min(h-1,y+r);v++)
    for(let u=x-r;u<=x+r;u++)if(Math.abs(d-L.d[v*w+u])<=1)count++
   f.push(count/(2*r+1)**2)
  }
  score[i]=1/(1+Math.exp(-mlp(f,nets[1])/0.9712787))
 }
 return {score,d:L.d,roi:(w-2*border)*h}
}
