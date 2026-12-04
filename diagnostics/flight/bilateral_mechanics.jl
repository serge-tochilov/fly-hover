# World axes are forward, left, up. The material right-hand wing uses the
# homologous reflected rest mesh. Its elastic state, loads and motion are live.
const M3 = SMatrix{3,3,Float64,9}
const V8 = SVector{8,Float64}
const V9 = SVector{9,Float64}
const V2 = SVector{2,Float64}
const AXES = M3(I)
const HAND = (AXES, @SMatrix([1. 0 0; 0 -1 0; 0 0 1]))
crossmat(v)=@SMatrix [0. -v[3] v[2]; v[3] 0. -v[1]; -v[2] v[1] 0.]

# Reweight existing mass points inside each body compartment. The target is
# the shift of the whole animal, including both unchanged wings and the legs.
function forward_com(a, shift_mm)
    iszero(shift_mm) && return a
    points=copy(a.points); λ=Z3
    for iteration in 1:25
        first_moment=Z3; derivative=zero(M3)
        for group in a.trunk_groups
            part=a.points[group]; mass=sum(p.m for p in part)
            center=sum(p.m*p.r for p in part)/mass
            arms=[(p.r-center)/MM for p in part]
            exponents=[dot(λ,r) for r in arms]
            weights=[p.m*exp(e-maximum(exponents)) for (p,e) in zip(part,exponents)]
            weights .*= mass/sum(weights)
            mean=sum(weights.*arms)/mass
            first_moment+=mass*mean
            for (i,p,w,r) in zip(group,part,weights,arms)
                points[i]=MassPoint(p.r,w,p.phi,p.abdomen)
                derivative+=w*(r-mean)*(r-mean)'
            end
        end
        error_moment=a.total*shift_mm*EX-first_moment
        norm(error_moment)/a.total<1e-11 && return merge(a,(;points))
        step=derivative\error_moment
        λ+=step/max(1.,norm(step)/4.)
    end
    error("Center-of-mass shift of $shift_mm mm exceeds the range of the anatomical mass points")
end

function rotate3(delta)
    θ=norm(delta); k=crossmat(delta)
    AXES+sinc(θ/π)*k+.5*sinc(θ/(2π))^2*k*k
end

struct FlightBody
    x::V3             # world origin, metres
    R::M3             # body to world
    socket::Float64   # shared elastic thoracic mode, millimetres
    abdomen::Float64  # abdominal pitch relative to body, radians
    v::V8             # world translation in mm/s, world omega, and two shape rates
end
struct FreeBody
    x::V3
    R::M3
    sockets::V2       # independent left and right socket deflection, mm
    abdomen::Float64
    v::V9             # translation, world omega, two sockets, abdominal pitch
end
linear(v)=V3(v[1],v[2],v[3])
angular(v)=V3(v[4],v[5],v[6])
function advance_body(b,acc,dt)
    mid=b.v+.5dt*acc
    FreeBody(b.x+MM*dt*linear(mid),rotate3(dt*angular(mid))*b.R,
             b.sockets+dt*V2(mid[7],mid[8]),b.abdomen+dt*mid[9],b.v+dt*acc)
end

function material(b,r,phi,abd,rv,ra,joint,side=r[2]>=0 ? 1 : 2)
    arm=abd ? pitchrot(b.abdomen)*(r-joint) : Z3
    ri=(abd ? joint+arm : r)+MM*b.sockets[side]*phi*EZ
    relv=rv+MM*b.v[6+side]*phi*EZ+b.v[9]*turn(arm)
    rela=ra+b.v[9]^2*turn(turn(arm))
    lever=b.R*ri; omega=angular(b.v)
    dz=MM*phi*b.R[:,3]
    J=hcat(MM*AXES,-crossmat(lever),side==1 ? dz : Z3,side==2 ? dz : Z3,b.R*turn(arm))
    bias=cross(omega,cross(omega,lever))+2cross(omega,b.R*relv)+b.R*rela
    (;J,bias,x=b.x+lever,velocity=MM*linear(b.v)+cross(omega,lever)+b.R*relv)
end

function mass_term(k,m)
    (;M=m*(k.J'*k.J),Q=m*k.J'*(GRAV-k.bias),mx=m*k.x,p=m*k.velocity,
      l=m*cross(k.x,k.velocity))
end

function body_balance(b,a,ws,wa,air,bodyQ,K)
    M=zero(SMatrix{9,9,Float64,81}); Q=bodyQ; xsum=Z3; P=Z3; L=Z3
    for p in a.points
        k=material(b,p.r,p.phi,p.abdomen,Z3,Z3,a.joint)
        u=mass_term(k,p.m); M+=u.M; Q+=u.Q; xsum+=u.mx; P+=u.p; L+=u.l
    end
    for side in 1:2
        H=HAND[side]; w=ws[side]; hinge=H*a.hinge
        k=material(b,hinge,1.,false,Z3,Z3,a.joint)
        f=air[side]
        Q+=k.J'*f.force+V9(0,0,0,f.moment...,0,0,0)
        for i in eachindex(a.wm)
            k=material(b,hinge+H*w.r[i],1.,false,H*w.v[i],H*wa[side][i],a.joint,side)
            u=mass_term(k,a.wm[i]); M+=u.M; Q+=u.Q; xsum+=u.mx; P+=u.p; L+=u.l
        end
    end
    # Passive compliance; the six rigid-body components receive no spring to ground.
    # Two half-stiffness socket springs reproduce the calibrated elastic energy
    # when they move together, while allowing differential loads to separate them.
    k=.5K*MM^2
    compliance=inv(M)
    sl=k*b.sockets[1]+.4sqrt(k/compliance[7,7])*b.v[7]
    sr=k*b.sockets[2]+.4sqrt(k/compliance[8,8])*b.v[8]
    Q-=V9(0,0,0,0,0,0,sl,sr,5e-9*b.abdomen+1e-9*b.v[9])
    (;acc=M\Q,com=xsum/a.total,P,L)
end

function rootloads(b,acc,a,w,side,tiltrate,tiltacc)
    H=HAND[side]; hinge=material(b,H*a.hinge,1.,false,Z3,Z3,a.joint)
    rootacc=hinge.J*acc+hinge.bias
    frame=b.R*H*w.W; omega=angular(b.v); alpha=angular(acc)
    forces=zeros(length(a.wm)); moment=Z3
    for i in eachindex(a.wm)
        lever=b.R*H*w.r[i]
        accel=GRAV-rootacc-cross(alpha,lever)-cross(omega,cross(omega,lever))-2cross(omega,b.R*H*w.v[i])
        tangent=cross(EY,w.r[i])
        accel-=b.R*H*(tiltacc*tangent+tiltrate^2*cross(EY,tangent)+2tiltrate*cross(EY,w.v[i]-tiltrate*tangent))
        f=a.wm[i]*(frame'*accel)
        moment+=cross(w.W'*w.r[i],f)
        forces[i]=f[3]
    end
    vcat(moment/F.span_m,forces)
end

struct WingPair{W} <: WaterLily.AbstractBody
    left::W
    right::W
end
@inline function WaterLily.measure(pair::WingPair,x,t=0;fastd²=Inf)
    l=WaterLily.measure(pair.left,x,t;fastd²)
    r=WaterLily.measure(pair.right,x,t;fastd²)
    l[1]<=r[1] ? l : r
end
@inline WaterLily.sdf(pair::WingPair,x,t=0;fastd²=Inf)=first(WaterLily.measure(pair,x,t;fastd²))

function wing_wall(b,a,side,s,geom,tilt,rate,dev,pivot,dx,base)
    H=HAND[side]
    W,_=F.frame_from_angles(geom.q,(0.,0.,0.),a.plane+rad2deg(tilt))
    frame=b.R*H*W
    root=material(b,H*a.hinge,1.,false,Z3,Z3,a.joint)
    # Angular velocity and torque are axial vectors under reflection.
    chirality=side==1 ? 1 : -1
    spin=angular(b.v)+chirality*b.R*H*(W*V3(s.omega)+rate*EY)
    setwall!(dev,geom.h,s.v,dx)
    F.pose(base,F.Mat(frame),F.Vec(spin*dx/F.speed_unit);root=pivot+F.Vec(root.x/dx),translation=F.Vec(root.velocity/F.speed_unit))
end

function wing_load(buf,sim,w,side,dx,basis)
    raw=F.face_traction!(buf,sim;wing=w,exterior=true,checkfinite=false)
    scale=F.rho*F.speed_unit^2*dx^2
    force=scale*(V3(raw[1:3])+V3(raw[4:6])); moment=scale*dx*(V3(raw[7:9])+V3(raw[10:12]))
    projected=vcat((side==1 ? 1 : -1)*(w.frame'*moment)/F.span_m,basis'*(scale*raw[13:12+F.nodes]))
    (;force,moment,projected,lateral_probes=round(Int,raw[end]))
end

function body_air!(b,a,pan,C,sim,buffers,pivot,dx)
    host,xyz,wind=buffers
    ks=[material(b,p.r,p.phi,p.abd,Z3,Z3,a.joint) for p in pan]
    for (i,k) in enumerate(ks)
        host[:,i]=pivot+k.x/dx
    end
    for d in 1:3
        lo,hi=extrema(@view host[d,:])
        2<lo && hi<size(sim.flow.p,d)-3 || error("body exited the air grid")
    end
    copyto!(xyz,host)
    @cuda threads=128 blocks=cld(length(pan),128) wind_kernel!(wind,sim.flow.u,xyz,0f0,false)
    velocities=Array(wind); Q=zero(V9)
    for (i,p) in enumerate(pan)
        k=ks[i]; rel=k.velocity-F.speed_unit*V3(@view velocities[:,i])
        if p.rod
            axis=normalize(b.R*p.area); vf=rel-axis*dot(axis,rel)
            f=-(.5F.rho*2.96*norm(p.area)*norm(vf))*vf
        else
            side=p.r[2]>=0 ? 1 : 2
            area=b.R*(p.abd ? pitchrot(b.abdomen)*p.area : p.area-MM*b.sockets[side]*p.gradphi*p.area[3]*EY)
            f=-(.5F.rho*C*max(0.,dot(rel,normalize(area)))^2)*area
        end
        Q+=k.J'*f
    end
    Q
end
