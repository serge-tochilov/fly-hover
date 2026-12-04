include("run_flow.jl")

function solidcall(pipe,request)
    println(pipe,JSON3.write(request))
    flush(pipe)
    s=JSON3.read(readline(pipe))
    (;q=Float64.(s.Q),omega=Float64.(s.Omega),h=Float64.(s.Height),v=Float64.(s.Speed),
      energy=s.Energy,thorax=s.Thorax,removed=s.Removed,thorax_speed=get(s,:ThoraxSpeed,0.),
      power_work=get(s,:PowerWork,0.),steering_work=get(s,:SteeringWork,0.),
      spring_work=get(s,:SpringWork,0.),
      internal_loss=get(s,:InternalLoss,0.),activation=get(s,:Activation,0.),
      motor=get(s,:Motor,nothing))
end

function setwall!(array,h,v,dx)
    peak=maximum(abs,h)
    peak<.5F.span_m || error("wing outside surface search range: $peak m")
    vals=hcat(h./dx,v./F.speed_unit)
    copyto!(array,reshape(Float32.(vals),F.nc+1,F.ns+1,2))
end

function load_on_wall!(buf,sim,dx,traction)
    f=traction(buf,sim)
    scale=F.rho*F.speed_unit^2*dx^2
    # First three entries are moment divided by span, so all iterates have force units.
    m=sim.body.frame'*(F.Vec(f[7:9])+F.Vec(f[10:12]))
    scale.*vcat(collect(m)./sim.body.span, f[13:end])
end

function candidate(pipe,l,dt,basis)
    solidcall(pipe,(;Action="try",Dt=dt,Moment=l[1:3].*F.span_m,Force=basis*l[4:end]))
end

function wallpose!(dev,base,s,plane,dx;geometry=s)
    setwall!(dev,geometry.h,s.v,dx)
    R,_=F.frame_from_angles(geometry.q,(0.,0.,0.),plane)
    F.pose(base,R,R*F.Vec(s.omega.*(dx/F.speed_unit)))
end

function air_integrals!(scratch,sim,dx)
    b=sim.body; u=sim.flow.u
    WaterLily.@inside scratch[I]=WaterLily.ke(I,u)*WaterLily.μ₀(WaterLily.sdf(b,WaterLily.loc(0,I,Float32)),.5f0)
    energy=Float64(sum(scratch))*F.rho*F.speed_unit^2*dx^3
    WaterLily.@inside scratch[I]=sum(abs2,WaterLily.S(I,u))*WaterLily.μ₀(WaterLily.sdf(b,WaterLily.loc(0,I,Float32)),.5f0)
    dissipation=2*Float64(sum(scratch))*F.rho*F.air_nu*F.speed_unit^2*dx
    energy,dissipation
end

# A spatial sample of the 3-D field for playback. Interpolate staggered face
# velocities to the pressure cell centers before sampling every third cell.
function record_airfield(stem,t,sim,dx,pivot)
    n = size(sim.flow.p,1)-2
    cells = 3:3:n+1
    if t==0
        axes = [(collect(cells) .- 1.5 .- pivot[i]) .* dx for i in 1:3]
        write(stem*"-flow-grid.json",JSON3.write((;axes_relative_to_hinge_m=axes)))
    end
    p = Array(sim.flow.p)
    u = Array(sim.flow.u)
    size_out=length(cells)
    field=Array{Float32}(undef,size_out,size_out,size_out,4)
    for dim in 1:3
        adjacent=ntuple(i -> i==dim ? cells .+ 1 : cells, 3)
        @views field[:,:,:,dim] .= (u[cells,cells,cells,dim] .+ u[adjacent...,dim]) .* (F.speed_unit/2)
    end
    @views field[:,:,:,4] .= p[cells,cells,cells].*(F.rho*F.speed_unit^2)
    open(stem*"-flow.f32",t==0 ? "w" : "a") do io
        write(io,Float32(t),field)
    end
end

function preparations!(sim,dev,base,pivot,dx,period,res,coeff,plane,prep,beats,stepcount)
    dt=period/stepcount
    for k in 1:beats*stepcount
        ph,spd=F.phase_speed(k/stepcount)
        u=mod(ph,1)*400
        j=min(floor(Int,u),399)
        a=prep[j+1]; b=prep[j+2]; v=u-j
        # Smoothly introduce the prepared membrane together with phase speed;
        # include its amplitude derivative in the prescribed wall velocity.
        cycles=k/stepcount
        growth=cycles<2 ? 200π/4*sinpi(cycles/2) : 0.
        h=(1-v)*a.h+v*b.h
        hd=(1-v)*a.v+v*b.v
        setwall!(dev,spd*h,spd^2*hd+growth*h,dx)
        body,_=motion("fly",base,pivot,coeff,plane,ph,spd/period)
        k>1 && dt>sim.flow.Δt[end] && error("preparation CFL exceeded")
        step!(sim,body,dt)
        if k%stepcount==0
            println("Prepared air cycle ",k÷stepcount); flush(stdout)
        end
    end
end

# Fixed-point coupling uses independently reversible fluid and structural trials.
# The previous fluid velocity and pressure are restored before every projection.
function release!(gridfile,recordfile,solid,dir,res,box,beats,millis;stepfactor=1)
    grid,coeff,plane=F.read_fly(gridfile,recordfile)
    rigid=get(ENV,"FLOW_SOLID","elastic")=="rigid"
    method=get(ENV,"FLOW_TRACTION",rigid ? "volume" : "face")
    method in ("face","volume") || error("unknown stress quadrature")
    traction=method=="face" ? F.face_traction! : F.traction!
    dev=CUDA.zeros(Float32,F.nc+1,F.ns+1,2)
    sim,pivot,dx,period=new_sim("fly",res,box,grid;surface=rigid ? nothing : CUDA.cudaconvert(dev))
    base=sim.body
    prep=map(readlines(joinpath(solid,"preparation.jsonl"))) do line
        s=JSON3.read(line)
        (;h=Float64.(s.Height),v=Float64.(s.Speed))
    end
    length(prep)==401 || error("incomplete wall preparation")
    warmcount=40ceil(Int,.55res)
    count=warmcount*stepfactor
    buf=CUDA.zeros(Float32,12+F.nodes)
    material_file=joinpath(solid,"flow-rib-case")
    rib_case=isfile(material_file) ? strip(read(material_file,String)) : "base"
    rib_case in ("base","soft5","soft10") || error("unknown prepared rib stiffness: $rib_case")
    modefile="modes-$rib_case-32.json"
    modes=JSON3.read(read(joinpath(solid,modefile),String))
    shapes=reduce(vcat,permutedims.(Float64.(row) for row in modes.Nodes))
    basis=rigid ? zeros(size(shapes,1),0) : svd(shapes;full=false).U
    # This orthogonal projection preserves all virtual work on the retained modes.
    project(f)=vcat(f[1:3],basis'*f[4:end])
    mkpath(dir)
    motor=get(ENV,"FLOW_MOTOR","off")
    motor in ("off","u1","u1gap") || error("unknown motor condition: $motor")
    powered=motor!="off"
    pitch_scale=parse(Float64,get(ENV,"FLOW_PITCH_STIFFNESS",powered ? "3" : "1"))
    isfinite(pitch_scale) && pitch_scale>=1 || error("FLOW_PITCH_STIFFNESS must be finite and at least one")
    rest_shift=parse(Float64,get(ENV,"FLOW_PITCH_REST_SHIFT_DEG",powered ? "-30" : "0"))
    isfinite(rest_shift) || error("FLOW_PITCH_REST_SHIFT_DEG must be finite")
    powered && (rigid || !(0<millis<=500)) && error("U1 needs the elastic wing and at most 500 ms of recorded drive")
    tag=(powered ? motor : rigid ? "rigid" : "release")*"-$res-$box-$count"
    method=="face" && (tag*="-face")
    linkage=get(ENV,"FLOW_LINKAGE",powered ? "fitted" : "lossless")
    linkage in ("fitted","lossless") || error("unknown linkage damping: $linkage")
    linkage=="fitted" && (tag*="-fitted")
    pitch_scale!=1 && (tag*="-pitch"*string(pitch_scale))
    rest_shift!=0 && (tag*=(rest_shift<0 ? "-restm" : "-restp")*string(abs(rest_shift)))
    chk=joinpath(dir,(rigid ? "rigid-warm" : "warm")*"-$res-$box-$beats-$warmcount")
    if rib_case!="base"
        tag*="-$rib_case"
        chk*="-$rib_case"
    end
    record_nodes = get(ENV,"FLOW_RECORD_WING","0")=="1"
    record_volume = record_nodes && get(ENV,"FLOW_RECORD_VOLUME","1")=="1"
    node_file=joinpath(dir,tag*"-height-m.f64")
    if isfile(chk*".json")
        info=JSON3.read(read(chk*".json",String))
        for (suffix,arr) in (("u",sim.flow.u),("p",sim.flow.p))
            host=Array{Float32}(undef,size(arr))
            open(io->read!(io,host),chk*"."*suffix)
            copyto!(arr,host)
        end
        empty!(sim.flow.Δt); append!(sim.flow.Δt,Float32.(info.history))
    else
        preparations!(sim,dev,base,pivot,dx,period,res,coeff,plane,prep,beats,warmcount)
        for (suffix,arr) in (("u",sim.flow.u),("p",sim.flow.p))
            write(chk*"."*suffix,vec(Array(arr)))
        end
        write(chk*".json",JSON3.write((;history=sim.flow.Δt)))
    end
    dt=period/count
    seconds=dt*dx/F.speed_unit
    backup_u=similar(sim.flow.u); backup_p=similar(sim.flow.p)
    mode_args = rib_case=="base" ? String[] : ["-release-modes=$modefile"]
    pitch_scale!=1 && push!(mode_args,"-pitch-stiffness-scale=$pitch_scale")
    rest_shift!=0 && push!(mode_args,"-pitch-rest-shift-deg=$rest_shift")
    cmd=addenv(Cmd(`./solid.test -test.run ^TestCFDServer\$ $mode_args`;dir=solid),"FLOW_LINKAGE"=>linkage)
    if rigid
        open(cmd,"r+") do pipe
            s=solidcall(pipe,(;Action="state"))
            open(joinpath(dir,"vacuum-"*tag*".csv"),"w") do io
                println(io,"t_s,thorax,energy_J")
                println(io,join((0.,s.thorax,s.energy),','))
                for n in 1:round(Int,millis*.001/seconds)
                    candidate(pipe,zeros(3),seconds,basis)
                    s=solidcall(pipe,(;Action="accept"))
                    println(io,join((n*seconds,s.thorax,s.energy),','))
                end
            end
            close(pipe.in);read(pipe,String)
        end
    end
    open(cmd,"r+") do pipe
        s=solidcall(pipe,(;Action="state"))
        if powered
            isnothing(s.motor) && error("rebuild the Go solid with prepare_solid.sh for the recorded motor protocol")
            get(s.motor,:pitch_stiffness_scale,1.0)==pitch_scale || error("solid and fluid disagree on pitch stiffness")
            get(s.motor,:pitch_rest_shift_deg,0.0)==rest_shift || error("solid and fluid disagree on pitch rest angle")
            meta=(;start_tick=s.motor.start_tick,tick_s=s.motor.tick_s,pause_ms=s.motor.pause_ms,
                   duration_ms=millis,linkage=linkage,pitch_stiffness_scale=pitch_scale,
                   pitch_stiffness_Nm_per_rad=get(s.motor,:pitch_stiffness_Nm_per_rad,nothing),
                   pitch_rest_shift_deg=rest_shift,pitch_rest_deg=get(s.motor,:pitch_rest_deg,nothing))
            write(joinpath(dir,tag*"-motor.json"),JSON3.write(meta))
        end
        sim.body=wallpose!(dev,base,s,plane,dx)
        load=project(load_on_wall!(buf,sim,dx,traction))
        init=s.energy
        airbuf=CUDA.zeros(Float32,size(sim.flow.p))
        probebuf=CUDA.zeros(Float32,F.ns*F.nc)
        budget=joinpath(dir,tag*"-air.jsonl")
        function save_air(t,s)
            ek,dissipation=air_integrals!(airbuf,sim,dx)
            jump=F.pressure_jump!(probebuf,sim).*(F.rho*F.speed_unit^2)
            record=(;t_ms=t,wing_thorax_energy_J=s.energy,one_wing_air_energy_J=ek,
                    system_energy_J=s.energy+2ek,one_wing_resolved_viscous_W=dissipation,pressure_jump_Pa=jump)
            open(io->println(io,JSON3.write(record)),budget,t==0 ? "w" : "a")
        end
        save_air(0.,s)
        record_volume && record_airfield(joinpath(dir,tag),0.,sim,dx,pivot)
        open(joinpath(dir,tag*".csv"),"w") do io
            header="t_ms,thorax,stroke_rad,deviation_rad,pitch_rad,energy_J,work_removed_J,max_abs_height_um,interface_iterations,load_residual,geometry_error_cells,midspan_camber_pct,geometry_corrections"
            println(io,header,powered ? ",thorax_rad_s,power_work_J,steering_work_J,internal_loss_J,power_activation,fluid_substeps" : "")
            function emit(t,s,it,residual,geom,corrections,pieces)
                first=10*(F.nc+1)+1
                mid=s.h[first:first+F.nc]
                camber=maximum(abs,mid.-range(mid[1],mid[end];length=length(mid)))/(grid[11][2]-grid[11][3])
                row=(t,s.thorax,s.q...,s.energy,s.removed,maximum(abs,s.h)*1e6,it,residual,geom,100camber,corrections)
                powered && (row=(row...,s.thorax_speed,s.power_work,s.steering_work,s.internal_loss,s.activation,pieces))
                println(io,join(row,','))
                if record_nodes
                    open(file->write(file,s.h),node_file,t==0 ? "w" : "a")
                end
            end
            function coupled_step(stepdt, physical_dt, load)
                copyto!(backup_u,sim.flow.u);copyto!(backup_p,sim.flow.p)
                nt,np=length(sim.flow.Δt),length(sim.pois.n)
                stable_dt=sim.flow.Δt[end]
                function restore!()
                    copyto!(sim.flow.u,backup_u); copyto!(sim.flow.p,backup_p)
                    resize!(sim.flow.Δt,nt); resize!(sim.pois.n,np)
                    sim.flow.Δt[end]=stable_dt
                end
                history_x=Vector{Float64}[]
                history_r=Vector{Float64}[]
                # Freeze the predicted geometry during the pressure/velocity solve.
                # This avoids changing the discrete pressure stencil between trials.
                geometry=candidate(pipe,load,physical_dt,basis)
                corrections=0
                for it in 1:45
                    it>1 && restore!()
                    trial=candidate(pipe,load,physical_dt,basis)
                    body=wallpose!(dev,base,trial,plane,dx;geometry)
                    step!(sim,body,stepdt)
                    measured=project(load_on_wall!(buf,sim,dx,traction))
                    r=measured-load
                    # Use a small fixed floor near zero crossing, in newtons.
                    residual=norm(r)/max(norm(measured),norm(load),1e-7)
                    isfinite(residual) || break
                    if residual<=.025
                        R,_=F.frame_from_angles(trial.q,(0.,0.,0.),plane)
                        geom=res*opnorm(Matrix(R-body.frame))+maximum(abs,trial.h-geometry.h)/dx
                        if geom>=.2
                            corrections+=1
                            corrections<=5 || break
                            geometry=merge(trial,(;q=(trial.q+geometry.q)/2,h=(trial.h+geometry.h)/2))
                            empty!(history_x);empty!(history_r)
                            continue
                        end
                        return (solidcall(pipe,(;Action="accept")),load,it,residual,geom,corrections)
                    end
                    push!(history_r,r); push!(history_x,load)
                    if length(history_x)>9
                        popfirst!(history_r); popfirst!(history_x)
                    end
                    delta=.15*r
                    if length(history_r)>1
                        dr=hcat(diff(history_r)...)
                        dl=hcat(diff(history_x)...)
                        weights=pinv(dr;rtol=1e-3)*r
                        delta-=(dl+.15*dr)*weights
                    end
                    load=load+delta*min(1.,2norm(r)/max(norm(delta),1e-30))
                end
                restore!()
                nothing
            end
            emit(0.,s,0,0.,0.,0,0)
            for n in 1:round(Int,millis*.001/seconds)
                remaining=64
                units=64
                pieces=it=corrections=0
                residual=geom=0.
                while remaining>0
                    units=min(units,remaining)
                    f=units/64
                    within_cfl=f*dt<=sim.flow.Δt[end]
                    step=within_cfl ? coupled_step(f*dt,f*seconds,load) : nothing
                    if isnothing(step)
                        powered && units>1 || error("CFD or interface step failed at $((n-1+(64-remaining)/64)*seconds*1000) ms (CFL satisfied: $within_cfl)")
                        units÷=2
                        continue
                    end
                    s,load,iterations,err,shift,revisions=step
                    it=max(it,iterations); residual=max(residual,err); geom=max(geom,shift)
                    corrections+=revisions
                    remaining-=units
                    pieces+=1
                end
                t=n*seconds*1000
                emit(t,s,it,residual,geom,corrections,pieces)
                if n%max(1,count÷40)==0
                    save_air(t,s)
                end
                if record_volume && n%(count÷10)==0
                    record_airfield(joinpath(dir,tag),t,sim,dx,pivot)
                end
                if n%20==0
                    @printf("%s %.3f ms E/E0 %.5f interface %d residual %.3g\n",tag,t,s.energy/init,it,residual)
                    flush(stdout); flush(io)
                end
                if abs(cos(s.q[2]))<=sind(1.)
                    powered && error("powered hinge reached Euler chart boundary at $t ms")
                    break
                end
            end
        end
        close(pipe.in)
        read(pipe,String)
    end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    length(ARGS) in (8,9) || error("usage: release.jl grid recording solid-dir output-dir span-cells box-spans warmup-cycles duration-ms [step-factor]")
    release!(ARGS[1],ARGS[2],abspath(ARGS[3]),abspath(ARGS[4]),parse.(Int,ARGS[5:7])...,
             parse(Float64,ARGS[8]);stepfactor=length(ARGS)==9 ? parse(Int,ARGS[9]) : 1)
end
