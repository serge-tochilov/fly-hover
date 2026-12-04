include("freeflight.jl")
include("bilateral_mechanics.jl")
using Serialization

function paircall(pipe,request)
    println(pipe,JSON3.write(request)); flush(pipe)
    reply=readline(pipe)
    startswith(reply,"[") || error("bilateral solid failed: $reply")
    map(JSON3.read(reply)) do x
        (;q=Float64.(x.Q),omega=Float64.(x.Omega),h=Float64.(x.Height),v=Float64.(x.Speed),
          thorax=x.Thorax,power_work=x.PowerWork,steering_work=x.SteeringWork)
    end
end

function pair_trial(pipe,loads,extra,dt,basis)
    width=size(basis,2)+3
    wings=ntuple(2) do side
        l=(@view loads[(side-1)*width+1:side*width])+extra[side]
        (;Moment=F.span_m*l[1:3],Force=basis*l[4:end])
    end
    paircall(pipe,(;Action="try",Dt=dt,Wings=wings))
end

function shared_step!(pipe,sim,b,acc,a,ws,last,dev,bases,pivot,dx,basis,buf,backup,dt,t,controller,maxdt)
    fd=dt*F.speed_unit/dx
    fd<=sim.flow.Δt[end] || return nothing
    predicted=advance_body(b,acc,dt); mid=advance_body(b,acc,.5dt)
    _,rate,tiltacc=sweep_state(controller,t+.5dt)
    angle,endrate,_=sweep_state(controller,t+dt)
    extra=map(1:2) do side
        l=rootloads(mid,acc,a,ws[side],side,rate,tiltacc)
        vcat(l[1:3],basis'*l[4:end])
    end
    u,p=backup; copyto!(u,sim.flow.u); copyto!(p,sim.flow.p)
    nt=length(sim.flow.Δt); np=length(sim.pois.n); olddt=sim.flow.Δt[end]
    function restore!()
        copyto!(sim.flow.u,u); copyto!(sim.flow.p,p)
        resize!(sim.flow.Δt,nt); resize!(sim.pois.n,np); sim.flow.Δt[end]=olddt
    end
    load=last
    geometry=pair_trial(pipe,load,extra,dt,basis)
    xs=Vector{Float64}[]; ds=Vector{Float64}[]
    fraction=.15; width=length(load)÷2; best=Inf
    for it in 1:(dt<=maxdt/16 ? 80 : 35)
        it>1 && restore!()
        trial=pair_trial(pipe,load,extra,dt,basis)
        if any(max(maximum(abs,x.h),maximum(abs,y.h))>=.5F.span_m for (x,y) in zip(trial,geometry))
            break
        end
        walls=ntuple(i->wing_wall(predicted,a,i,trial[i],geometry[i],angle,endrate,dev[i],pivot,dx,bases[i]),2)
        step!(sim,WingPair(walls...),fd)
        air=ntuple(i->wing_load(buf,sim,walls[i],i,dx,basis),2)
        measured=vcat(air[1].projected,air[2].projected); d=measured-load
        residual=maximum(1:2) do side
            k=(side-1)*width+1:side*width
            norm(view(d,k))/max(norm(view(load,k)),norm(view(measured,k)),1e-7)
        end
        isfinite(residual) || break
        best=min(best,residual)
        if residual<=.025
            geometry_error=maximum(1:2) do side
                A,_=F.frame_from_angles(trial[side].q,(0.,0.,0.),a.plane+rad2deg(angle))
                B,_=F.frame_from_angles(geometry[side].q,(0.,0.,0.),a.plane+rad2deg(angle))
                bases[side].span*opnorm(Matrix(A-B))+maximum(abs,trial[side].h-geometry[side].h)/dx
            end
            if geometry_error<=.15
                return (;s=paircall(pipe,(;Action="accept")),air,last=measured,iterations=it,residual,geometry_error)
            end
            geometry=map((x,y)->merge(x,(;q=.5(x.q+y.q),h=.5(x.h+y.h))),trial,geometry)
            empty!(xs); empty!(ds); continue
        end
        push!(xs,load); push!(ds,d)
        length(xs)>9 && (popfirst!(xs);popfirst!(ds))
        delta=fraction*d
        if length(ds)>1
            dr=hcat(diff(ds)...); delta-=(hcat(diff(xs)...)+fraction*dr)*(pinv(dr;rtol=1e-3)*d)
        end
        load+=delta*min(1.,2norm(d)/max(norm(delta),1e-30))
    end
    dt<=maxdt/128 && @printf("Interface at %.6f ms, dt %.4f µs, residual %.3g\n",1000t,1e6dt,best)
    restore!(); nothing
end

function lab_nodes(wall,dev,a,pivot,dx)
    h=vec(Array(@view dev[:,:,1]))
    [dx*(V3(wall.root-pivot)+wall.frame*(a.flat[i]/dx+h[i]*EZ)) for i in eachindex(h)]
end

# Extend the far field only when the fly approaches a streamwise boundary.
# Coincident samples, including the old ghost planes, keep their actual values.
function restore_field!(dest,source,pad)
    if pad==0
        copyto!(dest,source)
        return
    end
    wide=Array{eltype(source)}(undef,size(dest)); n=size(source,1)
    selectdim(wide,1,pad+1:pad+n).=source
    for j in 1:pad
        fraction=(j-1)/pad
        selectdim(wide,1,j).=fraction.*selectdim(source,1,1)
        selectdim(wide,1,size(wide,1)+1-j).=fraction.*selectdim(source,1,n)
    end
    copyto!(dest,wide)
end

function bilateral_flight(solid,out;res=24,hold_ms=30.,free_ms=60.,shape=(128,112,224),stride=16)
    mkpath(out); isempty(readdir(out)) || error("choose an empty run directory")
    grid,_,_=F.read_fly(joinpath(solid,"grid.json"),joinpath(@__DIR__,"../../data/recording.json"))
    anatomy_file=joinpath(@__DIR__,"anatomy/body.json")
    a=anatomy(anatomy_file,joinpath(solid,"grid.json");wing_mass_scale=1.295031055900621)
    shift_mm=parse(Float64,get(ENV,"BILATERAL_COM_MM","0"))
    a=forward_com(a,shift_mm)
    a=merge(a,(;plane=a.plane-25)); pan,C=panels(a,anatomy_file)
    modes=JSON3.read(read(joinpath(solid,"modes-soft10-32.json"),String))
    basis=svd(reduce(vcat,permutedims.(Float64.(row) for row in modes.Nodes));full=false).U
    dx=F.span_m/res; dt=.005/560; held=round(Int,hold_ms*.001/dt); total=round(Int,(hold_ms+free_ms)*.001/dt)
    held%stride==0 && total%stride==0 || error("release and end must coincide with recorded fields")
    restart=get(ENV,"BILATERAL_CHECKPOINT",""); ck=isempty(restart) ? nothing : deserialize(restart)
    pad=0; earlier_grids=NamedTuple[]
    if ck!==nothing
        ck.dx==dx && ck.dt==dt && ck.stride==stride || error("checkpoint lattice or clock mismatch")
        ck.held!=held && ck.n>min(ck.held,held) && error("a new release phase requires a still-held checkpoint")
        extra=shape[1]-ck.shape[1]
        extra>=0 && iseven(extra) && ck.shape[2:3]==shape[2:3] || error("only centered fore-aft extension is supported")
        pad=extra÷2
        prior=JSON3.read(read(joinpath(dirname(restart),"wake","grid.json"),String))
        for g in get(prior,:earlier_grids,[])
            push!(earlier_grids,(;through_step=Int(g.through_step),shape_xyz=Tuple(Int.(g.shape_xyz)),offset_x=Int(g.offset_x)+pad))
        end
        pad>0 && push!(earlier_grids,(;through_step=ck.n,shape_xyz=ck.shape,offset_x=pad))
    end
    pivot=F.Vec(shape[1]÷2,shape[2]÷2,shape[3]-2res)
    dev=ntuple(_->CUDA.zeros(Float32,F.nc+1,F.ns+1,2),2)
    bases=ntuple(i->F.Wing(pivot,F.ident,F.origin,F.origin,Float32(res),(1f0+sqrt(3f0))/2,false,
                           F.planform("fly",res,grid),CUDA.cudaconvert(dev[i])),2)
    buf=CUDA.zeros(Float32,13+F.nodes); xyz=CUDA.zeros(Float32,3,length(pan))
    buffers=(zeros(Float32,size(xyz)),xyz,similar(xyz))
    b=FreeBody(Z3,pitchrot(a.theta0),zero(V2),0,zero(V9)); acc=zero(V9)
    controller=SweepFeedback(deg2rad(8.),.015,.0025)
    cmd=Cmd(`./solid.test -test.run ^TestCFDServer\$ -release-modes=modes-soft10-32.json -thorax-spring-scale=1.34 -stroke-spring-scale=3.95 -spring-ramp-ms=5 -wing-mass-scale=1.295031055900621 -deviation-stiffness-scale=8 -pitch-stiffness-scale=2 -pitch-rest-shift-deg=0 -mirror-link -muscle-gain=1.2 -flip-stiffness-nNm=7 -flip-angle-deg=47`;dir=solid)
    meta=(;medium="air",res,shape,ms=(held+round(Int,free_ms*.001/dt))*dt*1000,hold_ms,free_ms,
          mass_kg=a.total,wing_mass_each_kg=sum(a.wm),dt_max_s=dt,wake_stride=stride,thrust_line="anatomical",
          body_drag=true,gravity_m_s2=GRAV,root_m=a.hinge,plane_deg=a.plane,theta0_rad=a.theta0,
          forward_com_shift_mm=shift_mm,mass_model="Internal density redistribution at fixed head, thorax, and abdomen mass and geometry",
          rigid_body_dof=6,elastic_body_dof=3,socket_stiffness_each_N_per_m=5.,elastic_modes_per_wing=size(basis,2),
          fluid="shared incompressible pressure and velocity, two moving immersed wings, stationary world grid",
          body_aerodynamics="hull and leg panels sample local shared fluid; panel forces act on the body only",
          initial_condition="quiescent shared air and both wings at rest in the calibrated reversal shape; distinct recorded steering on each side",
          traction="exterior pressure and viscous stress integrated on each wing",
          neural_tick_start=25000,motor_command=cmd.exec,force_residual_limit=.025,wall_mismatch_limit_cells=.15)
    write(joinpath(out,"meta.json"),JSON3.write(meta))
    open(addenv(cmd,"FLOW_BILATERAL"=>"1","FLOW_LINKAGE"=>"fitted","FLOW_MOTOR"=>"u1"),"r+") do pipe
        s=paircall(pipe,(;Action="state")); ws=map(x->wingkin(x,a),s)
        walls=ntuple(i->wing_wall(b,a,i,s[i],s[i],0.,0.,dev[i],pivot,dx,bases[i]),2)
        sim=Simulation(shape,(0f0,0f0,0f0),Float32(res);U=1f0,ν=Float32(F.air_nu/(dx*F.speed_unit)),Δt=.5f0,
                       body=WingPair(walls...),ϵ=.5f0,T=Float32,mem=CuArray)
        backup=(similar(sim.flow.u),similar(sim.flow.p)); field=wake_recorder(joinpath(out,"wake"),sim,pivot,dx,stride,dt;bilateral=true,earlier_grids)
        air=ntuple(i->wing_load(buf,sim,walls[i],i,dx,basis),2)
        last=vcat(air[1].projected,air[2].projected); Q=zero(V9); wa=ntuple(_->fill(Z3,length(a.wm)),2)
        bal=body_balance(b,a,ws,wa,air,Q,10.)
        release_com=bal.com; previous_com=bal.com; beat_t=NaN; previous_angle=s[1].q[1]; impulse=Z3
        drive=1.2; bias=0.; t=0.; previous_force=Z3
        open(joinpath(out,"trajectory.jsonl"),"w") do io
            function emit(n,it,residual,ge)
                row=(;t,com=bal.com,P=bal.P,L=bal.L,origin=b.x,rotation=Tuple(b.R),body_velocity=b.v,
                     body_acceleration=acc,socket_mm=sum(b.sockets)/2,sockets_mm=b.sockets,abdomen_pitch=b.abdomen,thorax=s[1].thorax,
                     wing_angles=[wing.q for wing in s],wing_air_N=[f.force for f in air],wing_moment_Nm=[f.moment for f in air],
                     body_Q=Q[SVector(1,2,3,4,5,6)],lateral_pressure_probes=[f.lateral_probes for f in air],
                     power_work_J=s[1].power_work,steering_work_J=s[1].steering_work,
                     drive,bias_deg=bias,tilt=sweep_state(controller,t)[1],iterations=it,residual,wall_error_cells=ge)
                println(io,JSON3.write(row))
                if n>=held && n%stride==0
                    pair=sim.body
                    nodes=(lab_nodes(pair.left,dev[1],a,pivot,dx),lab_nodes(pair.right,dev[2],a,pivot,dx))
                    clearance=minimum(min(x[d]/dx+pivot[d],shape[d]-x[d]/dx-pivot[d]) for wing in nodes for x in wing for d in 1:3)
                    clearance>4 || error("wing reached boundary buffer at $(1000t) ms, clearance $clearance cells")
                    name=save_field!(field,n,sim)
                    pose=(;step=n,t,file=name,com=bal.com,vcom=bal.P/a.total,body_origin=b.x,body_rotation=Tuple(b.R),
                          body_pitch=asin(clamp(b.R[3,1],-1,1)),abdomen_pitch=b.abdomen,socket=MM*sum(b.sockets)/2,sockets=MM*b.sockets,
                          sweep_tilt=row.tilt,wing=nodes[1],right_wing=nodes[2],boundary_clearance_cells=clearance)
                    open(f->println(f,JSON3.write(pose)),joinpath(field.path,"frames.jsonl"),"a")
                end
            end
            first=1
            if ck===nothing
                emit(0,0,0.,0.)
            else
                parent=dirname(restart); first=ck.n+1
                legacy=ck.b isa FlightBody
                legacy && ck.n>held && error("a one-socket free trajectory cannot initialize independent socket motion")
                dshift=shift_mm-get(ck,:forward_com_shift_mm,0.)
                !iszero(dshift) && ck.n>held && error("change the mass distribution at or before release")
                com_offset=MM*dshift*ck.b.R[:,1]
                for line in eachline(joinpath(parent,"trajectory.jsonl"))
                    row=JSON3.read(line); row.t>ck.t+1e-12 && break
                    if legacy
                        row=merge((;row...),(;body_velocity=zeros(9),body_acceleration=zeros(9),sockets_mm=zeros(2),body_Q=row.body_Q[1:6]))
                    end
                    !iszero(dshift) && (row=merge((;row...),(;com=V3(row.com)+com_offset)))
                    println(io,JSON3.write(row))
                end
                oldindex=joinpath(parent,"wake","frames.jsonl")
                if isfile(oldindex)
                    open(joinpath(field.path,"frames.jsonl"),"w") do ix
                        for line in eachline(oldindex)
                            f=JSON3.read(line); f.step>ck.n && break
                            f.step<held && continue
                            hardlink(joinpath(parent,"wake",f.file),joinpath(field.path,f.file))
                            pose=(;f...)
                            legacy && (pose=merge(pose,(;sockets=zeros(2))))
                            !iszero(dshift) && (pose=merge(pose,(;com=V3(f.com)+com_offset)))
                            println(ix,JSON3.write(pose))
                        end
                    end
                end
                s=paircall(pipe,(;Action="restore",Checkpoint=JSON3.read(ck.solid)))
                b=legacy ? FreeBody(ck.b.x,ck.b.R,zero(V2),ck.b.abdomen,zero(V9)) : ck.b
                acc=legacy ? zero(V9) : ck.acc; t=ck.t; controller=ck.controller
                angle,rate,_=sweep_state(controller,t); ws=map(x->wingkin(x,a,angle,rate),s)
                walls=ntuple(i->wing_wall(b,a,i,s[i],s[i],angle,rate,dev[i],pivot,dx,bases[i]),2)
                sim.body=WingPair(walls...); WaterLily.measure!(sim)
                restore_field!(sim.flow.u,ck.u,pad); restore_field!(sim.flow.p,ck.p,pad)
                empty!(sim.flow.Δt); append!(sim.flow.Δt,ck.dt_history)
                last=ck.last; release_com=ck.release_com+com_offset; previous_com=ck.previous_com+com_offset; beat_t=ck.beat_t
                previous_angle=ck.previous_angle; impulse=ck.impulse; previous_force=ck.previous_force
                drive=ck.drive; bias=ck.bias
                println("Restored accepted bilateral state at ",1000t," ms");flush(stdout)
            end
            for n in first:total
                left=256; units=256; worst=0.; it=0; geo=0.
                while left>0
                    units=min(left,units); δ=dt*units/256
                    trial=shared_step!(pipe,sim,b,acc,a,ws,last,dev,bases,pivot,dx,basis,buf,backup,δ,t,controller,dt)
                    if isnothing(trial)
                        units>1 || error("bilateral coupling failed at $(1000t) ms")
                        units÷=2; continue
                    end
                    last=trial.last; air=trial.air; s=trial.s
                    angle,rate,_=sweep_state(controller,t+δ)
                    next=map(x->wingkin(x,a,angle,rate),s)
                    wa=ntuple(i->(next[i].v.-ws[i].v)./δ,2)
                    midw=ntuple(i->(;r=(next[i].r.+ws[i].r)./2,v=(next[i].v.+ws[i].v)./2),2)
                    mid=advance_body(b,acc,.5δ)
                    Q=body_air!(mid,a,pan,C,sim,buffers,pivot,dx)
                    aa=n<=held ? zero(V9) : body_balance(mid,a,midw,wa,air,Q,10.).acc
                    b=advance_body(b,aa,δ); acc=aa; ws=next; t+=δ; left-=units
                    isfinite(norm(b.v)) && maximum(abs,b.sockets)<.1 && abs(b.abdomen)<.5 || error("body elasticity out of range at $(1000t) ms")
                    worst=max(trial.residual,worst); it=max(trial.iterations,it); geo=max(geo,trial.geometry_error)
                end
                force=air[1].force+air[2].force+linear(Q)/MM
                impulse+=dt*(force+previous_force)/2; previous_force=force
                if n%4==0
                    bal=body_balance(b,a,ws,wa,air,Q,10.)
                    if n==held
                        release_com=bal.com
                    end
                    if previous_angle<0<=s[1].q[1] && t>=.005
                        if isfinite(beat_t)
                            period=t-beat_t; vel=(bal.com-previous_com)/period
                            demand=EZ
                            if beat_t>=hold_ms*.001
                                demand-=(1100*(bal.com-release_com)+75vel)/9.80665
                                t>=hold_ms*.001+.010 && steer_after_beat!(controller,t,vel[1])
                            end
                            err=demand-impulse/(period*a.total*9.80665)
                            drive=clamp(drive+clamp(.24err[3],-.13,.13),.5,2.4)
                            bias=clamp(bias+clamp(12err[1],-5.,5.),-30.,30.)
                            paircall(pipe,(;Action="trim",DriveGain=drive,FlipBiasDeg=bias))
                        end
                        beat_t=t; previous_com=bal.com; impulse=Z3
                    end
                    previous_angle=s[1].q[1]; emit(n,it,worst,geo)
                end
                if n%112==0
                    @printf("%.1f ms | COM (%.3f, %.3f, %.3f) mm | wing strokes %.2f / %.2f deg\n",
                            1000t,(1000bal.com)...,rad2deg(s[1].q[1]),rad2deg(s[2].q[1]));flush(stdout);flush(io)
                end
                if n%560==0 && n<total
                    println(pipe,JSON3.write((;Action="checkpoint")));flush(pipe); solidstate=readline(pipe)
                    saved=(;n,t,shape,dx,dt,held,stride,b,acc,controller,last,release_com,previous_com,beat_t,previous_angle,forward_com_shift_mm=shift_mm,
                        impulse,previous_force,drive,bias,solid=solidstate,dt_history=copy(sim.flow.Δt),u=Array(sim.flow.u),p=Array(sim.flow.p))
                    path=joinpath(out,"restart.jls"); serialize(path*".tmp",saved); mv(path*".tmp",path;force=true)
                end
            end
        end
        # EOF lets the Go fixture finish and write its final test status.
        close(pipe.in)
        read(pipe, String)
    end
end
if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    if length(ARGS)==2
        bilateral_flight(ARGS...)
    elseif length(ARGS)==8
        bilateral_flight(ARGS[1],ARGS[2];res=parse(Int,ARGS[3]),hold_ms=parse(Float64,ARGS[4]),free_ms=parse(Float64,ARGS[5]),
                         shape=Tuple(parse.(Int,ARGS[6:8])))
    else
        error("bilateral_flight.jl SOLID OUTPUT [cells_per_span held_ms free_ms nx ny nz]")
    end
end
