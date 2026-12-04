# WaterLily stores each velocity half a cell behind the pressure center along
# its own axis. Save collocated SI vectors on the complete physical grid.
@inline function wake_cell(u,faces,i,j,k)
    @inbounds begin
        v=F.Vec(u[i,j,k,1]+u[i+1,j,k,1],u[i,j,k,2]+u[i,j+1,k,2],
                u[i,j,k,3]+u[i,j,k+1,3])*(Float32(F.speed_unit)/2)
        open=min(faces[i,j,k,1],faces[i+1,j,k,1],faces[i,j,k,2],
                 faces[i,j+1,k,2],faces[i,j,k,3],faces[i,j,k+1,3])
    end
    v,UInt8(open>=.5f0)
end

function wake_kernel!(out,mask,u,faces)
    n=(blockIdx().x-1)*blockDim().x+threadIdx().x
    n>length(mask) && return
    I=CartesianIndices(mask)[n]; i,j,k=Tuple(I)
    v,open=wake_cell(u,faces,i+1,j+1,k+1)
    @inbounds for component in 1:3
        out[I,component]=v[component]
    end
    @inbounds mask[I]=open
    return
end

function wake_recorder(path,sim,pivot,dx,stride,dt;bilateral=false,earlier_grids=[])
    isdir(path) && !isempty(readdir(path)) && error("wake destination already contains a recording: $path")
    mkpath(path)
    shape=size(sim.flow.p).-2
    metadata=(;shape_xyz=shape, spacing_m=dx, first_center_xyz_m=dx*(F.Vec(.5,.5,.5)-pivot),
               components=("forward","left","up"), velocity_frame="inertial", velocity_units="m/s",
               time_step_s=dt*stride,
               field_layout="gzip of little-endian float32 [component,z,y,x] followed by uint8 [z,y,x]",
               mask="1 where all six adjacent faces are at least half open to fluid",
               pose_units="COM, wing nodes and body origin in metres; angles in radians; socket offset in metres")
    metadata=merge(metadata,bilateral ? (;resolved_wings=("left","right")) : (;single_resolved_wing="left"))
    if !isempty(earlier_grids)
        metadata=merge(metadata,(;earlier_grids,unrecorded_mask=2,
                       extension="Larger fore-aft extent on the same fixed laboratory lattice. Earlier fields retain their measured extents."))
    end
    ENDIAN_BOM==0x04030201 || error("raw field writer expects little endian")
    write(joinpath(path,"grid.json"),JSON3.write(metadata))
    velocity=CUDA.zeros(Float32,shape...,3); mask=CUDA.zeros(UInt8,shape...)
    (;path,velocity,mask,host=Array{Float32}(undef,size(velocity)),host_mask=Array{UInt8}(undef,shape...))
end

function save_field!(r,step,sim)
    @cuda threads=256 blocks=cld(length(r.mask),256) wake_kernel!(r.velocity,r.mask,sim.flow.u,sim.flow.μ₀)
    copyto!(r.host,r.velocity); copyto!(r.host_mask,r.mask)
    name="field-"*lpad(step,6,'0')*".raw.gz"
    path=joinpath(r.path,name)
    open(pipeline(`gzip -1 -n -c`;stdout=path*".tmp"),"w") do io
        write(io,r.host,r.host_mask)
    end
    mv(path*".tmp",path)
    name
end

function save_wake!(r,step,t,sim,dev,pivot,dx,a,q,com,vcom,angle)
    name=save_field!(r,step,sim)
    wall=sim.body; surface=vec(Array(@view dev[:,:,1]))
    wing=[dx*(V3(wall.root-pivot)+wall.frame*(a.flat[i]/dx+surface[i]*EZ)) for i in eachindex(a.flat)]
    row=(;step,t,file=name,com,vcom,wing,body_origin=MM*(q[1]*EX+q[2]*EZ),
          body_pitch=q[3], socket=MM*q[4], abdomen_pitch=q[5], sweep_tilt=angle)
    open(joinpath(r.path,"frames.jsonl"),"a") do io
        println(io,JSON3.write(row))
    end
end
