module Flow3D

using CUDA, WaterLily, StaticArrays, LinearAlgebra, JSON3

const Vec = SVector{3,Float32}
const Mat = SMatrix{3,3,Float32,9}
const ident = Mat(I)
const origin = zero(Vec)
const rho = 1.225
const air_nu = 1.5e-5
const span_m = 2.6241e-3
const speed_unit = 2.5
const ns = 20
const nc = 8
const nodes = (ns+1)*(nc+1)

rot_x(a) = (c=cos(a); s=sin(a); Mat(1,0,0, 0,c,s, 0,-s,c))
rot_y(a) = (c=cos(a); s=sin(a); Mat(c,0,-s, 0,1,0, s,0,c))
rot_z(a) = (c=cos(a); s=sin(a); Mat(c,s,0, -s,c,0, 0,0,1))

struct Wing{S} <: WaterLily.AbstractBody
    root::Vec
    frame::Mat
    omega::Vec               # world angular velocity, in inverse solver time
    translation::Vec         # root velocity
    span::Float32            # the span in grid cells (disk diameter in disk case)
    half_thickness::Float32
    disk::Bool
    rows::NTuple{21,Vec}     # span, leading x, trailing x, all in grid cells
    surface::S               # optional device array of heights and transverse speeds
end

function pose(b::Wing, frame, omega; root=b.root, translation=origin)
    Wing(root,frame,omega,translation,b.span,b.half_thickness,b.disk,b.rows,b.surface)
end

@inline function wing_cell(b, x, y)
    s = clamp(y / b.span * ns, 0f0, Float32(ns))
    i = min(floor(Int32,s), Int32(ns-1)) + Int32(1)
    v = s - (i-1)
    a, c = @inbounds b.rows[i], b.rows[i+1]
    lead = a[2] + v*(c[2]-a[2])
    trail = a[3] + v*(c[3]-a[3])
    chord = max(lead-trail,1f-5)
    frac = clamp((lead-x)/chord,0f0,1f0)
    u = frac*nc
    j = min(floor(Int32,u),Int32(nc-1)) + Int32(1)
    sweep = ((1-frac)*(c[2]-a[2])+frac*(c[3]-a[3]))*ns/b.span
    i,j,v,u-(j-1),lead,trail,chord,sweep
end

@inline function sheet(::Nothing, cell, b)
    (0f0,0f0,0f0,0f0)
end
@inline function sheet(surface, cell, b)
    i,j,v,u,lead,trail,chord,sweep = cell
    @inbounds begin
        a,b0,c,d = surface[j,i,1],surface[j+1,i,1],surface[j,i+1,1],surface[j+1,i+1,1]
        av,bv,cv,dv = surface[j,i,2],surface[j+1,i,2],surface[j,i+1,2],surface[j+1,i+1,2]
    end
    zx = -nc*((1-v)*(b0-a)+v*(d-c))/chord
    zy = ns*((1-u)*(c-a)+u*(d-b0))/b.span - zx*sweep
    ((1-v)*((1-u)*a+u*b0)+v*((1-u)*c+u*d), zx, zy,
     (1-v)*((1-u)*av+u*bv)+v*((1-u)*cv+u*dv))
end

# Signed distance and outward in-plane normal of the polygon. The nearest edge
# also defines the rim for the numerical minimum thickness of the membrane.
@inline function outline(b, x, y, inside)
    best = typemax(Float32)
    bx, by = 0f0, 0f0
    for i in 1:ns
        a,c = @inbounds b.rows[i], b.rows[i+1]
        for k in 2:3
            dy, dx = c[1]-a[1], c[k]-a[k]
            h = clamp(((x-a[k])*dx+(y-a[1])*dy)/(dx*dx+dy*dy),0f0,1f0)
            rx,ry = x-a[k]-h*dx,y-a[1]-h*dy
            d2 = rx*rx+ry*ry
            if d2<best
                best,bx,by = d2,rx,ry
            end
        end
    end
    sign = ifelse(inside,-1f0,1f0)
    d = sqrt(best)
    sign*d, Vec(bx,by,0)*sign/max(d,1f-8)
end

@inline function WaterLily.measure(b::Wing, world, t=0; fastd²=Inf)
    r = world-b.root
    x,y,z = b.frame' * r
    s = b.span
    bound = b.disk ? max(abs(z)-b.half_thickness,hypot(x,y)-s/2) :
            max(abs(z)-b.half_thickness-(isnothing(b.surface) ? 0f0 : s*.5f0),
                -y,y-s,abs(x)-s)
    bound>3.5f0 && return (bound,origin,origin)
    if b.disk
        rr = hypot(x,y)
        edge, edir = rr-s/2, Vec(x,y,0)/max(rr,1f-8)
        w,zx,zy,vz = 0f0,0f0,0f0,0f0
    else
        cell = wing_cell(b,x,y)
        w,zx,zy,vz = sheet(b.surface,cell,b)
        abs(z-w)>4f0*sqrt(1+zx*zx+zy*zy)+b.half_thickness &&
            return (4f0,origin,origin)
        edge,edir = outline(b,x,y,0<=y<=s && cell[6]<=x<=cell[5])
    end
    normal = Vec(-zx,-zy,1)/sqrt(1+zx*zx+zy*zy)
    face = abs(z-w)*normal[3]-b.half_thickness
    fdir = copysign(1f0,z-w)*normal
    outer = hypot(max(edge,0f0),max(face,0f0))
    d = outer + min(max(edge,face),0f0)
    n = outer>1f-7 ? (max(edge,0f0)*edir+max(face,0f0)*fdir)/outer : (edge>face ? edir : fdir)
    (d, b.frame*n, b.translation + cross(b.omega,r) + b.frame[:,3]*vz)
end

@inline function WaterLily.sdf(b::Wing,x,t=0;fastd²=Inf)
    first(WaterLily.measure(b,x,t;fastd²))
end

function read_fly(grid_path,capture_path)
    rows = JSON3.read(read(grid_path,String)).rows
    capture = JSON3.read(read(capture_path,String))
    [(Float64.(r) .* .001) for r in rows], [Float64.(v) for v in capture.drive.neutral], capture.planeDeg
end

function fly_kinematics(coeff,plane,phase,rate)
    angles = collect(coeff[1])
    rates = zeros(3)
    for k in 1:(length(coeff)÷2)
        s,c = sincos(2π*k*phase)
        angles .+= coeff[2k].*c .+ coeff[2k+1].*s
        rates .+= (2π*k*rate) .* (coeff[2k+1].*c .- coeff[2k].*s)
    end
    frame_from_angles(angles,rates,plane)
end

function frame_from_angles(q, rates, plane)
    stroke,deviation,pitch = q
    base = rot_y(deg2rad(plane))
    swing = base*rot_x(stroke)
    spanframe = swing*rot_z(-deviation)
    R = spanframe*rot_y(pitch)
    om = base[:,1]*rates[1] - swing[:,3]*rates[2] + spanframe[:,2]*rates[3]
    R,Vec(om)
end

function reference_kinematics(phase,rate)
    s,c = sincos(2π*phase)
    stroke = .35π*c
    alpha = π/2-π/4*s
    base = rot_z(stroke)
    R = base*rot_y(-alpha)
    om = Vec(0,0,-.35π*s*2π*rate) + base[:,2]*(π/4*c*2π*rate)
    R,Vec(om),base[:,1]
end

# Two physical periods ramp the phase velocity smoothly from rest to 200 Hz.
function phase_speed(cycles)
    cycles >= 2 && return (cycles-1,1.)
    (cycles/2-sinpi(cycles/2)/π, (1-cospi(cycles/2))/2)
end

# Accumulate stresses on the solid. WaterLily's pressure and viscous measure
# helpers use the opposite sign, the force exerted on the air.
function traction_kernel!(out,p,u,nu,b)
    k = (blockIdx().x-1)*blockDim().x+threadIdx().x
    nx,ny,nz = size(p).-2
    k>nx*ny*nz && return
    q = k-1
    I = CartesianIndex(q%nx+2,q÷nx%ny+2,q÷(nx*ny)+2)
    x = WaterLily.loc(0,I,Float32)
    d,n,_ = WaterLily.measure(b,x)
    abs(d)>=1 && return
    weight = WaterLily.kern(d)
    fp = -(@inbounds p[I])*weight*n
    fv = 2f0*nu*weight*(WaterLily.S(I,u)*n)
    r = x-b.root
    mp,mv = cross(r,fp),cross(r,fv)
    for a in 1:3
        CUDA.@atomic out[a] += fp[a]
        CUDA.@atomic out[3+a] += fv[a]
        CUDA.@atomic out[6+a] += mp[a]
        CUDA.@atomic out[9+a] += mv[a]
    end
    if !b.disk
        lx,ly,lz = b.frame' * r
        i,j,v,w = wing_cell(b,lx,ly)
        node = (i-1)*(nc+1)+j
        fz = dot(fp+fv,b.frame[:,3])
        CUDA.@atomic out[12+node] += fz*((1-v)*(1-w))
        CUDA.@atomic out[12+node+1] += fz*((1-v)*w)
        CUDA.@atomic out[12+node+nc+1] += fz*(v*(1-w))
        CUDA.@atomic out[12+node+nc+2] += fz*(v*w)
    end
    return
end

function traction!(buf,sim)
    fill!(buf,0)
    count = prod(size(sim.flow.p).-2)
    @cuda threads=256 blocks=cld(count,256) traction_kernel!(buf,sim.flow.p,sim.flow.u,sim.flow.ν,sim.body)
    Array(buf)
end

# Probe dimensional pressure on the fluid side of the numerical top and bottom
# faces, including the intervening transfer through the air grid.
@inline function sample_pressure(p,x)
    y=x.+1.5f0
    i=floor.(Int32,y)
    v=y-i
    acc=0f0
    for k in 0:1, j in 0:1, h in 0:1
        w=(h==1 ? v[1] : 1-v[1])*(j==1 ? v[2] : 1-v[2])*(k==1 ? v[3] : 1-v[3])
        acc+=w*(@inbounds p[i[1]+h,i[2]+j,i[3]+k])
    end
    acc
end

# Pressure in an isolated solid cell has no physical gauge. Exclude every
# stencil corner whose cell is separated from the air on any of its faces.
# Re-normalizing the remaining interpolation weights preserves a constant field.
@inline function exterior_pressure(p,faces,point,normal,sheet_normal=normal)
    # For strongly curved membrane panels the local normal can meet another
    # part of the membrane. Its height is single-valued along the sheet normal.
    for (offset,direction) in ((0f0,normal),(.5f0,normal),(1f0,normal),
                               (2f0,normal),(3f0,normal),(2f0,sheet_normal),
                               (4f0,sheet_normal),(6f0,sheet_normal),(9f0,sheet_normal))
        y=point+offset*direction.+1.5f0
        i=floor.(Int32,y); v=y-i
        (i[1]<2 || i[2]<2 || i[3]<2 || i[1]+2>size(p,1) ||
         i[2]+2>size(p,2) || i[3]+2>size(p,3)) && continue
        total=0f0; weight=0f0
        for z in 0:1, yj in 0:1, x in 0:1
            a,b,c=i[1]+x,i[2]+yj,i[3]+z
            w=(x==1 ? v[1] : 1-v[1])*(yj==1 ? v[2] : 1-v[2])*(z==1 ? v[3] : 1-v[3])
            @inbounds open=min(faces[a,b,c,1],faces[a+1,b,c,1],faces[a,b,c,2],
                               faces[a,b+1,c,2],faces[a,b,c,3],faces[a,b,c+1,3])
            if open>=.5f0
                total+=w*(@inbounds p[a,b,c]); weight+=w
            end
        end
        weight>=.1f0 && return total/weight
    end
    Float32(NaN)
end

# With two nearby wings the normal can run along a blocked gap. Search laterally
# for the nearest resolved fluid on the same side of the panel. Keep the usual
# one-wing stencil on every face where it is available. Distances in grid cells.
@inline function neighboring_pressure(p,faces,point,normal)
    y=point.+1.5f0; center=round.(Int32,y)
    for radius in (2,4,7)
        total=0f0; weights=0f0
        for dz in -radius:radius, dy in -radius:radius, dx in -radius:radius
            i=center[1]+dx; j=center[2]+dy; k=center[3]+dz
            (i<2 || j<2 || k<2 || i+1>=size(p,1) || j+1>=size(p,2) || k+1>=size(p,3)) && continue
            r=Vec(i-y[1],j-y[2],k-y[3]); r2=dot(r,r)
            (r2>radius^2 || dot(r,normal)<-.25f0) && continue
            @inbounds wet=min(faces[i,j,k,1],faces[i+1,j,k,1],faces[i,j,k,2],
                              faces[i,j+1,k,2],faces[i,j,k,3],faces[i,j,k+1,3])
            wet<.5f0 && continue
            value=@inbounds p[i,j,k]
            if isfinite(value)
                weight=inv((.25f0+r2)^2)
                total+=weight*value; weights+=weight
            end
        end
        weights>0 && return total/weights
    end
    Float32(NaN)
end

function probe_kernel!(out,p,b)
    k=threadIdx().x+(blockIdx().x-1)*blockDim().x
    k>ns*nc && return
    i,j=(k-1)÷nc+1,(k-1)%nc+1
    a,c=@inbounds b.rows[i],b.rows[i+1]
    u=(j-.5f0)/nc
    x=((1-u)*(a[2]+c[2])+u*(a[3]+c[3]))/2
    y=(a[1]+c[1])/2
    h,zx,zy,_=sheet(b.surface,wing_cell(b,x,y),b)
    n=b.frame*normalize(Vec(-zx,-zy,1))
    m=b.root+b.frame*Vec(x,y,h)
    off=(b.half_thickness+.8f0)*n
    @inbounds out[k]=sample_pressure(p,m-off)-sample_pressure(p,m+off)
    return
end

function pressure_jump!(buf,sim)
    @cuda threads=128 blocks=cld(length(buf),128) probe_kernel!(buf,sim.flow.p,sim.body)
    Array(buf)
end

# Thin-sheet traction from pressures and velocity gradients sampled in the air.
# A force at a material quadrature point and its 4 nodal shares have identical
# virtual work for the bilinear membrane modes. The porous transition layer can
# contain isolated pressure cells as its stencil changes during deformation.
@inline function sample_strain(u,x)
    y=x.+1.5f0; i=floor.(Int32,y); v=y-i
    S=zero(Mat)
    for k in 0:1, j in 0:1, h in 0:1
        w=(h==1 ? v[1] : 1-v[1])*(j==1 ? v[2] : 1-v[2])*(k==1 ? v[3] : 1-v[3])
        S+=w*WaterLily.S(CartesianIndex(Int(i[1]+h),Int(i[2]+j),Int(i[3]+k)),u)
    end
    S
end

function face_kernel!(out,p,u,nu,b,faces)
    k=threadIdx().x+(blockIdx().x-1)*blockDim().x
    k>ns*nc && return
    i,j=(k-1)÷nc+1,(k-1)%nc+1
    a,c=@inbounds b.rows[i],b.rows[i+1]
    frac=(j-.5f0)/nc
    x=((1-frac)*(a[2]+c[2])+frac*(a[3]+c[3]))/2
    y=(a[1]+c[1])/2
    h,zx,zy,_=sheet(b.surface,wing_cell(b,x,y),b)
    dn=b.frame*Vec(-zx,-zy,1)
    r=b.frame*Vec(x,y,h)
    m=b.root+r; normal=normalize(dn); offset=(b.half_thickness+.8f0)*normal
    area=(a[2]+c[2]-a[3]-c[3])*(c[1]-a[1])/(2nc)
    if isnothing(faces)
        jump=sample_pressure(p,m-offset)-sample_pressure(p,m+offset)
    else
        minus=exterior_pressure(p,faces,m-offset,-normal,-b.frame[:,3])
        plus=exterior_pressure(p,faces,m+offset,normal,b.frame[:,3])
        if length(out)>12+nodes
            if !isfinite(minus)
                minus=neighboring_pressure(p,faces,m-offset,-normal)
                CUDA.@atomic out[13+nodes]+=1f0
            end
            if !isfinite(plus)
                plus=neighboring_pressure(p,faces,m+offset,normal)
                CUDA.@atomic out[13+nodes]+=1f0
            end
        end
        jump=minus-plus
    end
    fp=jump*area*dn
    fv=2f0*nu*area*(sample_strain(u,m+offset)-sample_strain(u,m-offset))*dn
    mp,mv=cross(r,fp),cross(r,fv)
    for d in 1:3
        CUDA.@atomic out[d] += fp[d]
        CUDA.@atomic out[3+d] += fv[d]
        CUDA.@atomic out[6+d] += mp[d]
        CUDA.@atomic out[9+d] += mv[d]
    end
    node=(i-1)*(nc+1)+j
    fz=dot(fp+fv,b.frame[:,3])/4
    for index in (node,node+1,node+nc+1,node+nc+2)
        CUDA.@atomic out[12+index] += fz
    end
    return
end

function face_traction!(buf,sim;exterior=false,wing=sim.body,checkfinite=true)
    fill!(buf,0)
    faces=exterior ? sim.flow.μ₀ : nothing
    @cuda threads=64 blocks=cld(ns*nc,64) face_kernel!(buf,sim.flow.p,sim.flow.u,sim.flow.ν,wing,faces)
    raw=Array(buf)
    checkfinite && exterior && !all(isfinite,raw) && error("wing face has no resolved exterior pressure stencil")
    raw
end

function planform(case,res,grid)
    if case == "reference"
        # Lauber et al. section 6. Ellipse of semispan 1, semichord 0.5,
        # centre at radius 1.5. Here the geometric span 2 is res grid cells.
        rows = ntuple(ns+1) do i
            a=(i-1)/ns
            x=.25res*sqrt(max(0.,1-(2a-1)^2))
            Vec(a*res,x,-x)
        end
        return rows
    end
    ntuple(i -> Vec(grid[i].*(res/span_m)), ns+1)
end

end
