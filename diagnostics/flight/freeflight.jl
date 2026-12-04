include("../flow3d/release.jl")
include("mechanics.jl")
include("airframe.jl")
include("periodic_release.jl")
include("sweep_feedback.jl")
include("wake_capture.jl")

function flight(solid,out;res=24,box=4,ms=18.,K=10.,warm=5,medium="air",steps=560,thrust_line="com",body_drag=true,
                thorax_scale=1.,stroke_scale=1.,ramp_ms=0.,lower_spans=0,wing_mass_scale=1.,
                muscle_gain=1.,deviation_scale=1.,pitch_stiffness=3.,pitch_rest_deg=-30.,
                pitch_bias=0.,pitch_cos=0.,pitch_sin=0.,plane_offset_deg=0.,mirror_link=false,hold_ms=0.,
                flip_k=0.,flip_angle_deg=45.,trim=false,periodic_release=false,
                forward_tilt_deg=0.,tilt_start_ms=0.,tilt_ramp_ms=10.,
                feedback_limit_deg=0.,braking_ms=15.,actuator_ms=2.5,wake_stride=0)
    medium in ("air","vacuum") || error("medium must be air or vacuum")
    thrust_line in ("com","anatomical") || error("thrust line must be com or anatomical")
    centered=thrust_line=="com"
    body_drag = medium == "air" && body_drag
    all(isfinite, (thorax_scale,stroke_scale,ramp_ms)) && min(thorax_scale,stroke_scale)>0 && ramp_ms>=0 ||
        error("invalid spring scales or ramp duration")
    lower_spans isa Integer && lower_spans>=0 || error("lower_spans must be a nonnegative integer")
    isfinite(wing_mass_scale) && wing_mass_scale>0 || error("wing mass scale must be positive and finite")
    all(isfinite,(muscle_gain,deviation_scale,pitch_stiffness,pitch_rest_deg,pitch_bias,pitch_cos,pitch_sin,plane_offset_deg)) &&
        muscle_gain>0 && min(deviation_scale,pitch_stiffness)>=1 || error("invalid flight tuning")
    isfinite(flip_k) && flip_k>=0 && 0<flip_angle_deg<90 || error("invalid feathering actuator")
    (!trim || (flip_k>0 && .5<=muscle_gain<=2.4 && medium=="air")) || error("hover trim requires active feathering in air")
    (!periodic_release || (thrust_line=="com" && hold_ms>=15 && medium=="air")) || error("periodic release requires a centered held air run")
    0<ms<=500 && K>0 || error("invalid duration or socket stiffness")
    0<=hold_ms<ms || error("body hold must end before the end of the run")
    (isfinite(forward_tilt_deg) && abs(forward_tilt_deg)<90 && tilt_ramp_ms>0 &&
     (forward_tilt_deg==0 || hold_ms<=tilt_start_ms<tilt_start_ms+tilt_ramp_ms<=ms)) ||
        error("the sweep-plane tilt must finish its ramp during free flight")
    feedback=feedback_limit_deg>0
    0<=feedback_limit_deg<90 && (!feedback || (trim && forward_tilt_deg==0 && hold_ms<=tilt_start_ms<ms)) ||
        error("feedback requires free trimmed flight and a separate sweep command")
    wake_stride isa Integer && wake_stride>=0 && wake_stride%4==0 && (wake_stride==0 || medium=="air") ||
        error("wake recording needs air and a positive multiple of four solver steps")
    controller=feedback ? SweepFeedback(deg2rad(feedback_limit_deg),.001braking_ms,.001actuator_ms) : nothing
    tilt_at(t)=feedback ? sweep_state(controller,t) : sweep_tilt(t,tilt_start_ms*.001,tilt_ramp_ms*.001,deg2rad(forward_tilt_deg))
    a=anatomy(joinpath(@__DIR__,"anatomy/body.json"),joinpath(solid,"grid.json");wing_mass_scale)
    grid,coeff,plane=F.read_fly(joinpath(solid,"grid.json"),joinpath(@__DIR__,"../../data/recording.json"))
    a=merge(a,(;plane=a.plane+plane_offset_deg))
    plane+=plane_offset_deg
    modes=JSON3.read(read(joinpath(solid,"modes-soft10-32.json"),String))
    basis=svd(reduce(vcat,permutedims.(Float64.(row) for row in modes.Nodes));full=false).U
    project(l)=vcat(l[1:3],basis'*l[4:end])
    dt=.005/steps; dx=F.span_m/res
    held_steps=round(Int,hold_ms*.001/dt)
    held_steps%4==0 && isapprox(held_steps*dt,hold_ms*.001;atol=1e-12) ||
        error("release must coincide with a recorded sample")
    n=box*res
    lower=lower_spans*res
    # Align the initially held wing with the validated single-wing CFD grid.
    oldroot=F.Vec(n/2,n/2-res/4,n/2+lower)
    pivot=oldroot-F.Vec(pitchrot(a.theta0)*a.hinge/dx)
    pan,C=panels(a,joinpath(@__DIR__,"anatomy/body.json"))
    dev=medium=="air" ? CUDA.zeros(Float32,F.nc+1,F.ns+1,2) : nothing
    base=medium=="air" ? F.Wing(oldroot,F.ident,F.origin,F.origin,Float32(res),(1f0+sqrt(3f0))/2,
                false,F.planform("fly",res,grid),CUDA.cudaconvert(dev)) : nothing
    q=V5(0,0,a.theta0,0,0); v=zero(V5); acc=zero(V5)
    tuning=thorax_scale==1 && stroke_scale==1 && ramp_ms==0 ? String[] :
        ["-thorax-spring-scale=$thorax_scale","-stroke-spring-scale=$stroke_scale","-spring-ramp-ms=$ramp_ms"]
    wing_mass_scale!=1 && push!(tuning,"-wing-mass-scale=$wing_mass_scale")
    mirror_link && push!(tuning,"-mirror-link")
    for (name,val,default) in (("muscle-gain",muscle_gain,1.),("deviation-stiffness-scale",deviation_scale,1.),
                               ("pitch-bias-nNm",pitch_bias,0.),("pitch-cos-nNm",pitch_cos,0.),("pitch-sin-nNm",pitch_sin,0.),
                               ("flip-stiffness-nNm",flip_k,0.),("flip-angle-deg",flip_angle_deg,45.))
        val!=default && push!(tuning,"-$name=$val")
    end
    cmd=addenv(Cmd(`./solid.test -test.run ^TestCFDServer\$ -release-modes=modes-soft10-32.json -pitch-stiffness-scale=$pitch_stiffness -pitch-rest-shift-deg=$pitch_rest_deg $tuning`;dir=solid),
               "FLOW_LINKAGE"=>"fitted","FLOW_MOTOR"=>"u1")
    mkpath(out)
    open(cmd,"r+") do pipe
        s=solidcall(pipe,(;Action="state")); w=wingkin(s,a)
        sim=wb=hb=xyzdev=nothing
        zeroair=(fw=Z3,mw=Z3,local_load=zeros(3+F.nodes),Q=zero(V5),pressQ=zero(V5))
        if medium=="air"
            body=posedwing(a,q,v,w.W,w.W*V3(s.omega),s.h,s.v,dev,pivot,dx,base)
            sim=Simulation((n,n,n+lower),(0f0,0f0,0f0),Float32(res);U=1f0,ν=Float32(F.air_nu/(dx*F.speed_unit)),
                           Δt=.1f0,body,ϵ=.5f0,T=Float32,mem=CuArray)
            wb=CUDA.zeros(Float32,12+F.nodes); hb=CUDA.zeros(Float32,3,length(pan)); xyzdev=similar(hb)
            warmcount=40ceil(Int,.55res)
            cache=get(ENV,"FLIGHT_WAKE_CACHE",out)
            chk=joinpath(cache,"warm-$res-$box-$warm-$warmcount-soft10")
            lower>0 && (chk *= "-lower$lower_spans")
            plane_offset_deg!=0 && (chk *= "-plane$(Float64(plane_offset_deg))")
            if isfile(chk*".json")
                info=JSON3.read(read(chk*".json",String))
                for (suffix,arr) in (("u",sim.flow.u),("p",sim.flow.p))
                    host=Array{Float32}(undef,size(arr))
                    open(io->read!(io,host),chk*"."*suffix);copyto!(arr,host)
                end
                empty!(sim.flow.Δt); append!(sim.flow.Δt,Float32.(info.history))
            else
                prep=map(readlines(joinpath(solid,"preparation.jsonl"))) do line
                    record=JSON3.read(line)
                    (;h=Float64.(record.Height),v=Float64.(record.Speed))
                end
                preparations!(sim,dev,base,oldroot,dx,F.speed_unit/(200dx),res,coeff,plane,prep,warm,warmcount)
                mkpath(cache)
                for (suffix,arr) in (("u",sim.flow.u),("p",sim.flow.p))
                    write(chk*"."*suffix,vec(Array(arr)))
                end
                write(chk*".json",JSON3.write((;history=sim.flow.Δt)))
            end
            sim.body=posedwing(a,q,v,w.W,w.W*V3(s.omega),s.h,s.v,dev,pivot,dx,base)
        end
        air=medium=="air" ? airloads!(wb,hb,xyzdev,sim,a,q,v,pivot,dx,pan,C;body_drag) : zeroair
        field=wake_stride>0 ? wake_recorder(joinpath(out,"wake"),sim,pivot,dx,wake_stride,dt) : nothing
        lastair=project(air.local_load)
        backup_u=medium=="air" ? similar(sim.flow.u) : nothing
        backup_p=medium=="air" ? similar(sim.flow.p) : nothing
        wing_a=fill(Z3,length(a.wm))
        meta=(;mass_kg=a.total, pitch=s.motor,res,box,ms,K_N_per_m=K,warm,steps,medium,dt_max_s=dt,
              theta0_rad=a.theta0,lower_rib_fraction=.1,plane_relative_deg=a.plane,gravity_m_s2=GRAV,
              wing_mass_each_kg=sum(a.wm),wing_mass_scale,plane_offset_deg,hold_ms,joint=a.joint,hinge=a.hinge,trunk_normal_coefficient=C,
              thrust_line,body_drag,lower_spans,trim,periodic_release,forward_tilt_deg,tilt_start_ms,tilt_ramp_ms,
              feedback_limit_deg,braking_ms,actuator_ms,wake_stride,
              body_aerodynamics="panel ram pressure in superposed isolated-wing wash; leg crossflow drag")
        write(joinpath(out,"meta.json"),JSON3.write(meta))
        trace=joinpath(out,"trajectory.jsonl")
        open(trace,"w") do io
            drive_setting=Float64(muscle_gain); bias_deg=0.
            function emit(t,b,it,resid)
                rec=(;t,q,v,acc,com=b.xcom,P=b.P,L=b.L,
                    hinge_force_N=b.H,hinge_moment_Nm=b.torque,thrust_routing_pitch_Nm=b.routing,
                    wing_air_N=air.fw,wing_air_moment_Nm=air.mw,
                    body_air_generalized=air.Q,body_pressure_generalized=air.pressQ,
                    wing_angles=s.q,wing_frame=w.W[:],wing_height_m=s.h,
                    thorax=s.thorax,power_work_J=s.power_work,steering_work_J=s.steering_work,spring_work_J=s.spring_work,iterations=it,residual=resid)
                trim && (rec=merge(rec,(;drive_setting,bias_deg)))
                (forward_tilt_deg!=0 || feedback) && (rec=merge(rec,(;commanded_plane_tilt_deg=rad2deg(tilt_at(t)[1]))))
                feedback && (rec=merge(rec,(;target_tilt_deg=rad2deg(controller.target),
                                             last_beat_vx_mm_s=1000controller.last_vx,steering_update_s=controller.time)))
                println(io,JSON3.write(rec))
            end
            initial=balance(q,v,a,w,wing_a,air.fw,air.mw,air.Q,K;centered)
            emit(0.,initial,0,0.)
            history=[(;t=0.,angle=s.q[1],momentum=held_momentum(initial),wrench=held_wrench(q,initial,air))]
            crossings=Int[]
            # Accumulate observed external force over complete stroke cycles.
            # The controller can change subsequent muscle torques only.
            last_angle=s.q[1]; last_t=0.; beat_t=NaN
            beat_force=Z3; beat_com=initial.xcom
            last_force=2air.fw+V3(air.Q[1],0.,air.Q[2])/MM
            function trim_after_beat(t,b)
                force=2air.fw+V3(air.Q[1],0.,air.Q[2])/MM
                beat_force+=(t-last_t)*(force+last_force)/2
                if last_angle<0<=s.q[1] && t>=ramp_ms*.001
                    if isfinite(beat_t) && t-beat_t>.0025
                        period=t-beat_t
                        vcom=(b.xcom-beat_com)/period
                        if feedback && beat_t>=hold_ms*.001 && t>=tilt_start_ms*.001
                            steer_after_beat!(controller,t,vcom[1])
                        end
                        # Suppress translation errors only after release.
                        demand=EZ
                        if beat_t>=hold_ms*.001
                            demand-=(1100*(b.xcom-initial.xcom)+75*vcom)/9.80665
                        end
                        err=demand-beat_force/(period*a.total*9.80665)
                        drive_setting=clamp(drive_setting+clamp(.24err[3],-.13,.13),.5,2.4)
                        bias_deg=clamp(bias_deg+clamp(12err[1],-5,5),-30.,30.)
                        solidcall(pipe,(;Action="trim",DriveGain=drive_setting,FlipBiasDeg=bias_deg))
                    end
                    beat_t=t; beat_com=b.xcom; beat_force=Z3
                end
                last_angle=s.q[1];last_t=t;last_force=force
            end
            function interval(δ)
                # Body motion is predicted, while fluid stresses and the live
                # massive wing converge on the same substep. Body acceleration
                # feeds the next substep, including root translation and rotation.
                vpred=v+δ*acc; qpred=q+δ*(v+.5δ*acc)
                qmid=(qpred+q)/2; vmid=(vpred+v)/2
                mid_angle,mid_rate,mid_accel=tilt_at(t+.5δ)
                wmid=mid_angle==0 ? w : wingkin(s,a,mid_angle,mid_rate)
                extra=project(baseload(qmid,vmid,acc,a,wmid,mid_rate,mid_accel))
                end_angle,end_rate,_=tilt_at(t+δ)
                end_plane=a.plane+rad2deg(end_angle)
                if medium=="vacuum"
                    candidate(pipe,extra,δ,basis)
                    return solidcall(pipe,(;Action="accept")),zeroair,zero(lastair),1,0.
                end
                fd=δ*F.speed_unit/dx
                fd<=sim.flow.Δt[end] || return nothing
                copyto!(backup_u,sim.flow.u); copyto!(backup_p,sim.flow.p)
                nt,np=length(sim.flow.Δt),length(sim.pois.n); olddt=sim.flow.Δt[end]
                function restore!()
                    copyto!(sim.flow.u,backup_u); copyto!(sim.flow.p,backup_p)
                    resize!(sim.flow.Δt,nt); resize!(sim.pois.n,np); sim.flow.Δt[end]=olddt
                end
                load=lastair
                geometry=candidate(pipe,load+extra,δ,basis)
                hist=Vector{Float64}[]; diffs=Vector{Float64}[]
                # A local stall can outlast the usual Anderson history. On
                # already refined steps retry from the best iterate with a
                # fresh history and different relaxation, at the same tolerance.
                refined=δ<=dt/32
                max_iter=refined ? 120 : 40
                best_resid=Inf; best_load=load; best_geometry=geometry; fraction=.15
                for it in 1:max_iter
                    it>1 && restore!()
                    if refined && it in (41,81)
                        load=best_load; geometry=best_geometry
                        empty!(hist);empty!(diffs)
                        fraction=it==41 ? .05 : .3
                    end
                    trial=candidate(pipe,load+extra,δ,basis)
                    # An extrapolated interface iterate can leave the surface
                    # search band while the last accepted wing is well inside.
                    # Reject the trial before the GPU wall buffer is touched.
                    if !(maximum(abs,geometry.h)<.5F.span_m && maximum(abs,trial.h)<.5F.span_m)
                        if δ<=dt/256
                            @printf("Surface-search limit at %.9f ms, trial %.4f mm, geometry %.4f mm, limit %.4f mm\n",
                                    1000t,1000*maximum(abs,trial.h),1000*maximum(abs,geometry.h),500*F.span_m)
                        end
                        restore!()
                        return nothing
                    end
                    W,_=F.frame_from_angles(geometry.q,(0.,0.,0.),end_plane)
                    spin=W*F.Vec(trial.omega)+F.Vec(0.,end_rate,0.)
                    B=posedwing(a,qpred,vpred,W,spin,geometry.h,trial.v,dev,pivot,dx,base)
                    step!(sim,B,fd)
                    raw=F.face_traction!(wb,sim)
                    measured=project((F.rho*F.speed_unit^2*dx^2)*vcat(
                        (B.frame'*(F.Vec(raw[7:9])+F.Vec(raw[10:12])))/B.span,raw[13:end]))
                    d=measured-load
                    resid=norm(d)/max(norm(load),norm(measured),1e-7)
                    isfinite(resid) || break
                    if refined && resid<best_resid
                        best_resid=resid; best_load=load; best_geometry=geometry
                    end
                    if resid<=.025
                        actual,_=F.frame_from_angles(trial.q,(0.,0.,0.),end_plane)
                        err=res*opnorm(Matrix(actual-W))+maximum(abs,trial.h-geometry.h)/dx
                        if err>.2
                            geometry=merge(trial,(;q=(trial.q+geometry.q)/2,h=(trial.h+geometry.h)/2))
                            empty!(hist);empty!(diffs)
                            continue
                        end
                        airnew=airloads!(wb,hb,xyzdev,sim,a,qpred,vpred,pivot,dx,pan,C;body_drag)
                        return solidcall(pipe,(;Action="accept")),airnew,measured,it,resid
                    end
                    push!(hist,load);push!(diffs,d)
                    if length(hist)>8
                        popfirst!(hist);popfirst!(diffs)
                    end
                    delta=fraction*d
                    if length(hist)>1
                        dr=hcat(diff(diffs)...)
                        delta-=(hcat(diff(hist)...)+fraction*dr)*(pinv(dr;rtol=1e-3)*d)
                    end
                    load=load+delta*min(1.,2norm(d)/max(norm(delta),1e-30))
                end
                δ<=dt/256 && @printf("Unresolved interface at %.9f ms, step %.5f µs, best force residual %.4g\n",1000t,1e6δ,best_resid)
                restore!()
                nothing
            end
            t=0.
            for nstep in 1:round(Int,ms*.001/dt)
                left=256; units=256; worst=0.; its=0
                while left>0
                    units=min(units,left); δ=dt*units/256
                    result=interval(δ)
                    if isnothing(result)
                        units>1 || error("interface failed at $t s")
                        units÷=2;continue
                    end
                    sn,air,lastair,it,resid=result
                    end_angle,end_rate,_=tilt_at(t+δ)
                    wn=wingkin(sn,a,end_angle,end_rate)
                    wing_a=(wn.v.-w.v)./δ
                    wm=(;W=wn.W,r=(wn.r.+w.r)./2,v=(wn.v.+w.v)./2)
                    midq=q+.5δ*v; midv=v+.5δ*acc
                    mid=balance(midq,midv,a,wm,wing_a,air.fw,air.mw,air.Q,K;centered)
                    acc=nstep<=held_steps ? zero(V5) : mid.acc
                    q+=δ*(v+.5δ*acc); v+=δ*acc; t+=δ; s=sn;w=wn
                    all(isfinite,q) && abs(q[4])<.10 && abs(q[5])<.5 || error("body outside reduced-mode range at $t: $q")
                    # Keep pressure probes and both wingtips inside the fluid grid.
                    clearance=min(dx*n/2-abs(q[1])*MM, dx*n/2-q[2]*MM, dx*(n/2+lower)+q[2]*MM)
                    F.span_m+norm(a.hinge)+3dx<clearance ||
                        error("insufficient box at $t s")
                    left-=units;worst=max(worst,resid); its=max(its,it)
                end
                if nstep%4==0 || nstep==round(Int,ms*.001/dt)
                    b=balance(q,v,a,w,wing_a,air.fw,air.mw,air.Q,K;centered)
                    if periodic_release && nstep<=held_steps
                        crossing=history[end].angle<0<=s.q[1]
                        push!(history,(;t,angle=s.q[1],momentum=held_momentum(b),wrench=held_wrench(q,b,air)))
                        crossing && push!(crossings,length(history))
                        if nstep==held_steps
                            target=periodic_momenta(history,crossings,t)
                            v=release_recoil(q,v,a,w,wing_a,air,K,target)
                            b=balance(q,v,a,w,wing_a,air.fw,air.mw,air.Q,K;centered)
                            acc=b.acc
                            println("Release recoil (mm/s, mm/s, deg/s): ",(v[1],v[2],rad2deg(v[3])))
                        end
                    end
                    trim && trim_after_beat(t,b)
                    emit(t,b,its,worst)
                    if !isnothing(field) && nstep>=held_steps && nstep%wake_stride==0
                        save_wake!(field,nstep,t,sim,dev,pivot,dx,a,q,b.xcom,b.P/a.total,tilt_at(t)[1])
                    end
                end
                if nstep%(steps÷5)==0
                    @printf("%s %.2f ms, thorax z %.4f mm, shear %.3f µm\n",medium,t*1000,q[2],q[4]*1000)
                    flush(stdout);flush(io)
                end
            end
        end
        close(pipe.in);read(pipe,String)
    end
end

function flight_cli(ARGS)
    if length(ARGS)==5 && ARGS[3]=="--case"
        cases=JSON3.read(read(ARGS[4],String))
        return flight(abspath(ARGS[1]),abspath(ARGS[2]);pairs(cases[Symbol(ARGS[5])])...)
    end
    (length(ARGS) in 8:10 || length(ARGS) in 13:15) || error("solid-directory output-directory --case cases.json name | cells/span ms socket-K warm-beats air|vacuum steps-per-5ms [com|anatomical] [body-on|body-off] [thorax-scale stroke-scale ramp-ms [extra-spans-below [wing-mass-scale]]]")
    body_mode=length(ARGS)>=10 ? ARGS[10] : "body-on"
    body_mode in ("body-on","body-off") || error("unknown body load mode")
    flight(abspath(ARGS[1]),abspath(ARGS[2]);res=parse(Int,ARGS[3]),ms=parse(Float64,ARGS[4]),
           K=parse(Float64,ARGS[5]),warm=parse(Int,ARGS[6]),medium=ARGS[7],steps=parse(Int,ARGS[8]),
           thrust_line=length(ARGS)>=9 ? ARGS[9] : "com",body_drag=body_mode=="body-on",
           thorax_scale=length(ARGS)>=13 ? parse(Float64,ARGS[11]) : 1.,
           stroke_scale=length(ARGS)>=13 ? parse(Float64,ARGS[12]) : 1.,
           ramp_ms=length(ARGS)>=13 ? parse(Float64,ARGS[13]) : 0.,
           lower_spans=length(ARGS)>=14 ? parse(Int,ARGS[14]) : 0,
           wing_mass_scale=length(ARGS)>=15 ? parse(Float64,ARGS[15]) : 1.)
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && flight_cli(ARGS)
