# X forward, Y left, Z dorsal. Positive body pitch raises the nose.
# Five coordinates: translations in mm, pitch in rad, socket shear in mm, abdominal pitch in rad.
const V3 = SVector{3,Float64}
const V5 = SVector{5,Float64}
const Z3 = zero(V3)
const EZ = V3(0,0,1)
const EY = V3(0,1,0)
const EX = V3(1,0,0)
const MM = .001
const GRAV = -9.80665EZ
pitchrot(t) = @SMatrix [cos(t) 0 -sin(t); 0 1 0; sin(t) 0 cos(t)]
turn(r) = V3(-r[3],0,r[1])
point(v) = MM*V3(v)
struct MassPoint
    r::V3
    m::Float64
    phi::Float64
    abdomen::Bool
end

function anatomy(file,gridfile;wing_mass_scale=1.)
    info=JSON3.read(read(file,String))
    hinge=point(info.hinge); joint=point(info.abdomen_joint)
    proxies=map(info.proxies) do e
        (;name=String(e.name),r=point(e.center),axes=point(e.radii),tilt=Float64(e.angle))
    end
    points=MassPoint[]
    masses=info.masses_mg
    for e in proxies
        mass=getproperty(masses,Symbol(e.name))*1.e-6
        # Six-point cubature of a homogeneous ellipsoid exactly reproduces its inertia.
        for i in 1:3, s in (-1,1)
            r=e.r+s*sqrt(3/5)*pitchrot(e.tilt)[:,i]*e.axes[i]
            phi=e.name=="thorax" ? (r[2]/hinge[2])^2 : 0.
            push!(points,MassPoint(r,mass/6,phi,e.name=="abdomen"))
        end
    end
    for id in unique(String(l.leg) for l in info.legs)
        parts=filter(l->l.leg==id,info.legs)
        volumes=[l.radius^2*norm(point(l.ends[1])-point(l.ends[2])) for l in parts]
        for (l,volume) in zip(parts,volumes)
            a,b=point.(l.ends)
            phi=(point(l.socket)[2]/hinge[2])^2
            for s in (-1,1)
                push!(points,MassPoint((a+b)/2+s*(b-a)/sqrt(12),masses.per_leg*1.e-6*volume/sum(volumes)/2,phi,false))
            end
        end
    end
    g=JSON3.read(read(gridfile,String))
    flat=[MM*V3(row[2]+(row[3]-row[2])*j/8,row[1],0) for row in g.rows for j in 0:8]
    wm=wing_mass_scale*masses.per_wing*1.e-6*Float64.(g.area)/sum(g.area)
    (;proxies, points, trunk_groups=[(6i-5):(6i) for i in eachindex(proxies)], hinge, joint, flat, wm, theta0=Float64(info.launch_pitch_rad),
      plane=info.source_stroke_plane_deg+rad2deg(info.launch_pitch_rad),total=sum(p.m for p in points)+2sum(wm))
end

function sweep_tilt(t, start, duration, angle)
    (angle == 0 || t <= start) && return (0., 0., 0.)
    t >= start+duration && return (angle, 0., 0.)
    u=(t-start)/duration
    # Quintic interpolation starts and ends at zero speed and acceleration.
    (angle*u^3*(10-15u+6u^2), angle*30u^2*(1-u)^2/duration,
     angle*60u*(1-u)*(1-2u)/duration^2)
end

function wingkin(s,a,tilt=0.,tilt_rate=0.)
    # Use double precision for differencing the body-relative momentum.
    p,d,h=s.q
    cx,sx=cos(p),sin(p); cz,sz=cos(-d),sin(-d)
    rx=@SMatrix [1 0 0;0 cx -sx;0 sx cx]
    rz=@SMatrix [cz -sz 0;sz cz 0;0 0 1]
    W=pitchrot(-deg2rad(a.plane)-tilt)*rx*rz*pitchrot(-h)
    om=V3(s.omega)
    r=[W*(a.flat[i]+EZ*s.h[i]) for i in eachindex(s.h)]
    v=[W*(cross(om,a.flat[i]+EZ*s.h[i])+EZ*s.v[i]) for i in eachindex(s.h)]
    if tilt_rate != 0
        for i in eachindex(v)
            v[i]+=tilt_rate*cross(EY,r[i])
        end
    end
    (;W,r,v)
end

function pointkin(q,v,R,r,phi,abd,rv,ra,joint)
    rel=abd ? pitchrot(q[5])*(r-joint) : Z3
    material=abd ? joint+rel : r
    vel=rv+(abd ? v[5]*turn(rel) : Z3)+MM*v[4]*phi*EZ
    acc=ra+(abd ? v[5]^2*turn(turn(rel)) : Z3)
    lever=R*(material+MM*q[4]*phi*EZ)
    Wv=R*vel
    J=hcat(MM*EX,MM*EZ,turn(lever),MM*phi*R[:,3],R*turn(rel))
    b=v[3]^2*turn(turn(lever))+2v[3]*turn(Wv)+R*acc
    x=MM*(q[1]*EX+q[2]*EZ)+lever
    velocity=MM*(v[1]*EX+v[2]*EZ)+v[3]*turn(lever)+Wv
    (;J,b,x,velocity)
end

function balance(q,v,a,w,wa,airwing,moment,airbody,K; centered=true,gravity=GRAV)
    R=pitchrot(q[3]); M=zero(SMatrix{5,5,Float64,25})
    Q=airbody; xsum=Z3; psum=Z3; L=0.
    function inertia(k,m)
        M+=m*(k.J'*k.J); Q+=m*k.J'*(gravity-k.b)
        xsum+=m*k.x; psum+=m*k.velocity; L+=m*dot(turn(k.x),k.velocity)
    end
    for p in a.points
        inertia(pointkin(q,v,R,p.r,p.phi,p.abdomen,Z3,Z3,a.joint),p.m)
    end
    h=pointkin(q,v,R,a.hinge,1.,false,Z3,Z3,a.joint)
    Q+=2*(h.J'*airwing+V5(0,0,-moment[2],0,0))
    kwing=map(eachindex(a.wm)) do i
        k=pointkin(q,v,R,a.hinge+w.r[i],1.,false,w.v[i],wa[i],a.joint)
        inertia(k,2a.wm[i])
        k
    end
    com=V3(xsum[1],0,xsum[3])/a.total
    # Replace the two wings' external aerodynamic wrench with its resultant
    # through the whole-animal COM. Internal inertial recoil and the body's own
    # aerodynamic moment remain in the equations. Pitch is a free coordinate.
    wing_pitch=2*(dot(turn(h.x-com),airwing)-moment[2])
    routing=centered ? -wing_pitch : 0.
    Q+=V5(0,0,routing,0,0)
    # A passive, volume-preserving lateral shear of the thorax and a basal
    # abdominal articulation. Critical damping uses the conditional mode mass.
    eff=1/inv(M)[4,4]
    c=2*.20*sqrt(K*MM^2*eff)
    Q-=V5(0,0,0,K*MM^2*q[4]+c*v[4],5e-9*q[5]+1e-9*v[5])
    acc=M\Q
    impulses=[a.wm[i]*(gravity-kwing[i].J*acc-kwing[i].b) for i in eachindex(a.wm)]
    H=airwing+sum(impulses)
    torque=moment+sum(cross(R*w.r[i],impulses[i]) for i in eachindex(impulses))
    # Bilateral y momentum cancels. Report the left socket force separately.
    (;acc,H,torque,routing,xcom=com,P=V3(psum[1],0,psum[3]),L)
end

# Fictitious loads in the translating, accelerating, rotating wing root.
# The live Go solid already carries its own motion relative to that root.
function baseload(q,v,acc,a,w,tilt_rate=0.,tilt_accel=0.)
    R=pitchrot(q[3])
    base=pointkin(q,v,R,a.hinge,1.,false,Z3,Z3,a.joint)
    ah=base.J*acc+base.b
    W=R*w.W
    normal=zeros(length(a.wm)); moment=Z3
    for i in eachindex(a.wm)
        lever=R*w.r[i]
        fi=GRAV-ah-acc[3]*turn(lever)-v[3]^2*turn(turn(lever))-2v[3]*turn(R*w.v[i])
        if tilt_rate != 0 || tilt_accel != 0
            tangent=cross(EY,w.r[i])
            relative=w.v[i]-tilt_rate*tangent
            fi-=R*(tilt_accel*tangent+tilt_rate^2*cross(EY,tangent)+2tilt_rate*cross(EY,relative))
        end
        localforce=a.wm[i]*(W'*fi)
        moment+=cross(w.W'*w.r[i],localforce)
        normal[i]=localforce[3]
    end
    vcat(moment/F.span_m,normal)
end
