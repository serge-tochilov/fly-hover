# The advancing wing sees the solved incompressible air. For the body we
# estimate incident wash from that wing and its mirror and apply drag on the
# individual material surfaces. This avoids unresolved wing/body pressure gaps.
function posedwing(a,q,v,wing,spin,h,hd,dev,pivot,dx,base)
    R=pitchrot(q[3])
    root=pointkin(q,v,R,a.hinge,1.,false,Z3,Z3,a.joint)
    W=F.Mat(R*wing); omega=-EY*v[3]+R*spin
    setwall!(dev,h,hd,dx)
    F.pose(base,W,F.Vec(omega*dx/F.speed_unit);root=pivot+F.Vec(root.x/dx),
           translation=F.Vec(root.velocity/F.speed_unit))
end

struct Panel
    r::V3
    area::V3        # outward area vector for hull, axial direction times frontal area for leg
    phi::Float64
    gradphi::Float64
    abd::Bool
    rod::Bool
end

function panels(a,infofile)
    points=Panel[]
    for (j,e) in enumerate(a.proxies), iz in 1:10, ia in 1:20
        z=(2iz-1)/10-1; s,c=sincospi((2ia-1)/20); r=sqrt(1-z^2)
        u=V3(r*c,r*s,z); R=pitchrot(e.tilt)
        pos=e.r+R*(e.axes.*u)
        inside=any(i!=j && norm((pitchrot(-b.tilt)*(pos-b.r))./b.axes)<1 for (i,b) in enumerate(a.proxies))
        inside && continue
        A=4π/200*prod(e.axes)*(R*(u./e.axes))
        thor=e.name=="thorax"
        push!(points,Panel(pos,A,thor ? (pos[2]/a.hinge[2])^2 : 0.,
                           thor ? 2pos[2]/a.hinge[2]^2 : 0.,e.name=="abdomen",false))
    end
    # Equivalent broadside drag in the anatomical sagittal plane. A panel's
    # normal pressure integrates to the measured whole-trunk C_D=1.41.
    trunk=normalize(a.proxies[1].r-a.proxies[3].r); dorsal=turn(trunk)
    area=sum(max(dot(p.area,dorsal),0) for p in points)
    weighted=sum(norm(p.area)*max(dot(normalize(p.area),dorsal),0)^3 for p in points)
    C=1.41*area/weighted
    info=JSON3.read(read(infofile,String))
    for leg in info.legs
        a0,b=point.(leg.ends); delta=b-a0
        push!(points,Panel((a0+b)/2,2MM*leg.radius*delta,(point(leg.socket)[2]/a.hinge[2])^2,0.,false,true))
    end
    points,C
end

@inline function wind_component(u,x,dim)
    # Staggered velocity lives half a cell back along its own component.
    p=x+F.Vec(1.5f0,1.5f0,1.5f0)+.5f0*F.Vec(dim==1,dim==2,dim==3)
    id=floor.(Int32,p); frac=p-id; val=0f0
    for k in 0:1, j in 0:1, i in 0:1
        a=(i==0 ? 1-frac[1] : frac[1])*(j==0 ? 1-frac[2] : frac[2])*(k==0 ? 1-frac[3] : frac[3])
        val+=a*(@inbounds u[id[1]+i,id[2]+j,id[3]+k,dim])
    end
    val
end
function wind_kernel!(out,u,xyz,mid,add_mirror=true)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    i>size(xyz,2) && return
    @inbounds x=F.Vec(xyz[1,i],xyz[2,i],xyz[3,i])
    mirror=F.Vec(x[1],2mid-x[2],x[3])
    for j in 1:3
        incident=wind_component(u,x,j)
        if add_mirror
            incident+=(j==2 ? -1 : 1)*wind_component(u,mirror,j)
        end
        @inbounds out[j,i]=incident
    end
    return
end

function airloads!(wingbuf,windbuf,xyzdev,sim,a,q,v,pivot,dx,pan,C;body_drag=true,exterior=false)
    b=sim.body; w=F.face_traction!(wingbuf,sim;exterior)
    scale=F.rho*F.speed_unit^2*dx^2
    fw=scale*V3(w[1:3]+w[4:6]); mw=scale*dx*V3(w[7:9]+w[10:12])
    local_load=scale*vcat((b.frame'*(F.Vec(w[7:9])+F.Vec(w[10:12])))/b.span,w[13:end])
    if !body_drag
        return (;fw,mw,local_load,Q=zero(V5),pressQ=zero(V5))
    end
    R=pitchrot(q[3])
    kin=[pointkin(q,v,R,p.r,p.phi,p.abd,Z3,Z3,a.joint) for p in pan]
    xyz=Matrix{Float32}(undef,3,length(pan))
    for (i,k) in enumerate(kin)
        xyz[:,i]=pivot+k.x/dx
    end
    for dim in 1:3
        lo,hi=extrema(view(xyz,dim,:))
        if dim==2
            lo,hi=min(lo,2pivot[2]-hi),max(hi,2pivot[2]-lo)
        end
        2<lo && hi<size(sim.flow.p,dim)-3 || error("body pressure points left axis $dim of the grid")
    end
    copyto!(xyzdev,xyz)
    @cuda threads=128 blocks=cld(length(pan),128) wind_kernel!(windbuf,sim.flow.u,xyzdev,pivot[2])
    wind=Array(windbuf); Q=zero(V5); pressQ=zero(V5)
    for (i,p) in enumerate(pan)
        k=kin[i]; rel=k.velocity-F.speed_unit*V3(wind[1,i],wind[2,i],wind[3,i])
        if p.rod
            axis=normalize(R*p.area)
            crossflow=rel-axis*dot(rel,axis)
            f=-(.5*F.rho*2.96*norm(p.area)*norm(crossflow))*crossflow
        else
            # Area is a covector under the volume-preserving thorax shear.
            area=R*(p.abd ? pitchrot(q[5])*p.area : p.area-MM*q[4]*p.gradphi*p.area[3]*EY)
            inward=max(0.,dot(rel,normalize(area)))
            f=-(.5*F.rho*C*inward^2)*area
            pressQ+=k.J'*f
        end
        Q+=k.J'*f
    end
    (;fw,mw,local_load,Q,pressQ)
end
