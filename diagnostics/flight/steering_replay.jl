include("freeflight.jl")

# Preserve the measured wing deformation and body motion in both branches so
# that their force difference isolates the change in the sweep plane.
function trajectory(path)
    rows=JSON3.read.(readlines(joinpath(path,"trajectory.jsonl")))
    t=[r.t for r in rows]
    q=[V5(r.q) for r in rows]; v=[V5(r.v) for r in rows]
    angles=[V3(r.wing_angles) for r in rows]
    h=[Float64.(r.wing_height_m) for r in rows]
    function slopes(x)
        map(eachindex(t)) do i
            a=max(1,i-1); b=min(length(t),i+1)
            (x[b]-x[a])/(t[b]-t[a])
        end
    end
    com=[V3(r.com) for r in rows]; momentum=[V3(r.P) for r in rows]
    (;t,q,v,angles,omega=slopes(angles),h,hd=slopes(h),com,momentum)
end

function interpolate_pose(time,data,rates,i,t)
    dt=time[i+1]-time[i]; u=clamp((t-time[i])/dt,0.,1.)
    a,b=data[i],data[i+1]; va,vb=rates[i],rates[i+1]
    p=(1-3u^2+2u^3)*a+(3u^2-2u^3)*b+dt*((u-2u^2+u^3)*va+(u^3-u^2)*vb)
    v=(6u*(1-u)/dt)*(b-a)+(1-4u+3u^2)*va+(3u^2-2u)*vb
    p,v
end

function steering_replay(solid,record,cache,out,angle,start_ms,ramp_ms;free_translation=false)
    m=JSON3.read(read(joinpath(record,"meta.json"),String)); d=trajectory(record)
    m.medium=="air" && m.lower_spans==0 && get(m,:forward_tilt_deg,0)==0 ||
        error("expected a recorded air run on the symmetric grid with a fixed mount")
    dt=m.dt_max_s; onset=start_ms/1000; ramp=ramp_ms/1000; res=m.res; box=m.box
    0<onset<onset+ramp<d.t[end] || error("tilt must fit inside the recorded interval")
    first=round(Int,onset/dt); last=round(Int,d.t[end]/dt)
    isapprox(onset,first*dt;atol=1e-12) || error("tilt must start on a solver step")
    grid=joinpath(solid,"grid.json")
    a=anatomy(joinpath(@__DIR__,"anatomy/body.json"),grid;wing_mass_scale=m.wing_mass_scale)
    shape,_,_=F.read_fly(grid,joinpath(@__DIR__,"../../data/recording.json"))
    dev=CUDA.zeros(Float32,F.nc+1,F.ns+1,2)
    sim,oldroot,dx,_=new_sim("fly",res,box,shape;surface=CUDA.cudaconvert(dev))
    base=sim.body; pivot=oldroot-F.Vec(pitchrot(a.theta0)*a.hinge/dx)
    chk=joinpath(cache,"warm-$res-$box-$(m.warm)-$(40ceil(Int,.55res))-soft10")
    m.plane_offset_deg!=0 && (chk *= "-plane$(Float64(m.plane_offset_deg))")
    for (suffix,arr) in (("u",sim.flow.u),("p",sim.flow.p))
        h=Array{Float32}(undef,size(arr))
        open(io->read!(io,h),chk*"."*suffix); copyto!(arr,h)
    end
    empty!(sim.flow.Δt); append!(sim.flow.Δt,JSON3.read(read(chk*".json",String)).history)
    buf=CUDA.zeros(Float32,12+F.nodes)
    pan,C=panels(a,joinpath(@__DIR__,"anatomy/body.json"))
    wind=CUDA.zeros(Float32,3,length(pan)); xyz=similar(wind)
    com_velocity=d.momentum./a.total
    pair_accel(load)=(EX*(2load.fw[1]+load.Q[1]/MM)+EZ*(2load.fw[3]+load.Q[2]/MM))/a.total+GRAV
    launch_acceleration=Z3
    function advance(io,steps,tilt;moving=false)
        i=clamp(searchsortedlast(d.t,onset),1,length(d.t)-1)
        position,velocity=interpolate_pose(d.t,d.com,com_velocity,i,onset)
        acceleration=launch_acceleration
        pair=Z3
        for j in steps
            # A tiny remainder after a CFL-limited step amplifies pressure
            # roundoff on projection. Split the output interval dyadically.
            left=1024; stride=1024
            while left>0
                stride=min(stride,left)
                while dt*stride/1024>sim.flow.Δt[end]*dx/F.speed_unit
                    stride>1 || error("air CFL step below replay resolution at step $j")
                    stride÷=2
                end
                step=dt*stride/1024; left-=stride; t=(j-left/1024)*dt
                i=clamp(searchsortedlast(d.t,t),1,length(d.t)-1)
                q,v=interpolate_pose(d.t,d.q,d.v,i,t)
                if moving
                    target,target_rate=interpolate_pose(d.t,d.com,com_velocity,i,t)
                    position+=step*(velocity+.5step*acceleration)
                    offset=(position-target)/MM
                    rate_offset=(velocity+step*acceleration-target_rate)/MM
                    q+=V5(offset[1],offset[3],0,0,0)
                    v+=V5(rate_offset[1],rate_offset[3],0,0,0)
                end
                angles,rates=interpolate_pose(d.t,d.angles,d.omega,i,t)
                h,hd=interpolate_pose(d.t,d.h,d.hd,i,t)
                rot,rate,_=sweep_tilt(t,onset,ramp,deg2rad(tilt))
                W,spin=F.frame_from_angles(angles,rates,m.plane_relative_deg+rad2deg(rot))
                wall=posedwing(a,q,v,W,V3(spin)+rate*EY,h,hd,dev,pivot,dx,base)
                step!(sim,wall,step*F.speed_unit/dx)
                if moving
                    load=airloads!(buf,wind,xyz,sim,a,q,v,pivot,dx,pan,C;body_drag=m.body_drag,exterior=true)
                    pair=2e6*load.fw
                    next_acc=pair_accel(load)
                    velocity+=.5step*(acceleration+next_acc)
                    acceleration=next_acc
                end
            end
            if j%4==0
                if moving
                    println(io,join((j*dt*1000,pair[1],pair[3],1000position[1],1000position[3],
                                     1000velocity[1],1000velocity[3]),','))
                else
                    raw=F.face_traction!(buf,sim;exterior=true)
                    pair=2e6*F.rho*F.speed_unit^2*dx^2*(raw[1:3]+raw[4:6])
                    println(io,join((j*dt*1000,pair[1],pair[3]),','))
                end
            end
            if j%round(Int,.01/dt)==0
                println("mount ",tilt," deg, replay ",j*dt*1000," ms"); flush(stdout)
            end
        end
    end
    mkpath(out)
    function record_range(name,steps,tilt;moving=false)
        open(joinpath(out,name*".csv"),"w") do io
            columns="time_ms,wing_pair_fx_uN,wing_pair_fz_uN"
            println(io,moving ? columns*",com_x_mm,com_z_mm,com_vx_mm_s,com_vz_mm_s" : columns)
            advance(io,steps,tilt;moving)
        end
    end
    record_range("common",1:first,0.)
    u,p=copy(sim.flow.u),copy(sim.flow.p)
    history=copy(sim.flow.Δt); count=length(sim.pois.n); checkpoint=sim.body
    i=clamp(searchsortedlast(d.t,onset),1,length(d.t)-1)
    h,hd=interpolate_pose(d.t,d.h,d.hd,i,onset)
    if free_translation
        q,v=interpolate_pose(d.t,d.q,d.v,i,onset)
        load=airloads!(buf,wind,xyz,sim,a,q,v,pivot,dx,pan,C;body_drag=m.body_drag,exterior=true)
        launch_acceleration=pair_accel(load)
    end
    branches=free_translation ? [("moving-original",0.,true),("moving-tilted",angle,true)] :
                                [("original",0.,false),("tilted",angle,false)]
    for (name,tilt,moving) in branches
        copyto!(sim.flow.u,u); copyto!(sim.flow.p,p)
        empty!(sim.flow.Δt); append!(sim.flow.Δt,history); resize!(sim.pois.n,count)
        # The wall object references the shared mutable surface on the GPU.
        setwall!(dev,h,hd,dx); sim.body=checkpoint
        moving && WaterLily.measure!(sim)
        println("Branch ",name); flush(stdout)
        record_range(name,first+1:last,tilt;moving)
    end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    (length(ARGS)==7 || (length(ARGS)==8 && ARGS[8]=="--free-translation")) ||
        error("solid-directory recorded-flight wake-cache output-dir angle-deg onset-ms ramp-ms [--free-translation]")
    steering_replay(ARGS[1:4]...,parse.(Float64,ARGS[5:7])...;free_translation=length(ARGS)==8)
end
