include("Flow3D.jl")
using .Flow3D, WaterLily, CUDA, StaticArrays, LinearAlgebra, JSON3, Printf
const F = Flow3D

function new_sim(case, res, box, grid; surface=nothing)
    n = res*box
    pivot = F.Vec(n/2, n/2-(case=="disk" ? 0 : res/4), n/2)
    b = F.Wing(pivot,F.ident,F.origin,F.origin,Float32(res),(1f0+sqrt(3f0))/2,
               case=="disk",F.planform(case,res,grid),surface)
    dx = F.span_m/res
    period = F.speed_unit/(200dx)
    nu = F.air_nu/(dx*F.speed_unit)
    if case=="reference"
        dx = 2/res
        period = 4*.35π*sqrt(2.5)/dx
        nu = π/(4dx*100)
    elseif case=="disk"
        nu = res/125000
    end
    sim = Simulation((n,n,n),(0f0,0f0,0f0),Float32(res);U=1f0,ν=Float32(nu),
                     Δt=.1f0,body=b,ϵ=.5f0,T=Float32,mem=CuArray)
    sim,pivot,dx,period
end

function step!(sim,body,dt)
    sim.body = body
    sim.flow.Δt[end] = Float32(dt)
    sim_step!(sim;poisson_kwargs=(;tol=2f-4,itmx=40))
end

function disk!(dir, res, box, grid)
    sim,root,_,_ = new_sim("disk",res,box,grid)
    base = sim.body
    buf = CUDA.zeros(Float32,12+F.nodes)
    a = .5/res
    dt = .0025res
    open(joinpath(dir,"disk-$res-$box.csv"),"w") do io
        println(io,"tU_over_D,pressure_added_mass,viscous_force_over_rho_a_D3,transverse_over_axial")
        for j in 1:12
            t=j*dt
            b = F.pose(base,F.ident,F.origin;root=root+F.Vec(0,0,a*t^2/2),translation=F.Vec(0,0,a*t))
            step!(sim,b,dt)
            f = F.traction!(buf,sim)
            println(io,join((t/res,-f[3]/(a*res^3),-f[6]/(a*res^3),hypot(f[1],f[2])/abs(f[3])),','))
        end
    end
end

function motion(case,base,pivot,coeff,plane,phase,speed)
    if case=="reference"
        R,om,tangent = F.reference_kinematics(phase,speed)
        offset = R[:,2]*(base.span/4)
        b = F.pose(base,R,om;root=pivot+offset,translation=cross(om,offset))
        return b,tangent
    end
    R,om = F.fly_kinematics(coeff,plane,phase,speed)
    F.pose(base,R,om),F.origin
end

# Same flat wing and coefficient as the existing Go panel law, under identical motion.
function drag_power(b)
    power = 0.
    for i in 1:F.ns, j in 1:F.nc
        a,c=b.rows[i],b.rows[i+1]
        u=(j-.5)/F.nc
        area=((a[2]-a[3]+c[2]-c[3])/2)*(c[1]-a[1])/F.nc
        lever=b.frame*F.Vec(((a[2]+c[2])*(1-u)+(a[3]+c[3])*u)/2,(a[1]+c[1])/2,0)
        speed=dot(b.translation+cross(b.omega,lever),b.frame[:,3])
        power-=abs(speed)^3*area
    end
    power
end

function field!(dir,tag,sim)
    # Coordinates in output are physical grid indices; reduce along y only for display.
    p=sim.flow.p
    vort=similar(p); fill!(vort,0)
    WaterLily.@inside vort[I]=WaterLily.ω_mag(I,sim.flow.u)
    write(joinpath(dir,tag*"-vorticity.f32"),vec(dropdims(maximum(vort[2:end-1,2:end-1,2:end-1];dims=2);dims=2) |> Array))
end

function divergence_check(dir,tag,sim)
    p=sim.flow.p; u=sim.flow.u; b=sim.body
    mask=similar(p); error=similar(p)
    fill!(mask,0); fill!(error,0)
    WaterLily.@inside mask[I]=Float32(WaterLily.sdf(b,WaterLily.loc(0,I,Float32))>3)
    WaterLily.@inside error[I]=mask[I]*WaterLily.div(I,u)
    count=Int64(round(Float64(sum(mask))))
    check=(;cells=count,maximum_abs=Float64(maximum(abs,error)),
            rms=sqrt(Float64(sum(abs2,error))/count),normalization="U_ref / grid spacing")
    write(joinpath(dir,tag*"-divergence.json"),JSON3.write(check))
end

function flapper!(dir,case,res,box,beats,grid,coeff,plane;fly_hz=nothing)
    sim,pivot,dx,period=new_sim(case,res,box,grid)
    if !isnothing(fly_hz)
        case=="fly" && isfinite(fly_hz) && fly_hz>0 || error("frequency requires a fly run and a positive, finite value")
        period *= 200/fly_hz
    end
    base=sim.body
    buf=CUDA.zeros(Float32,12+F.nodes)
    probes=CUDA.zeros(Float32,F.ns*F.nc)
    tag="$case-$res-$box"
    isnothing(fly_hz) || (tag *= "-$(fly_hz)Hz")
    wforce=case=="reference" ? 1/(.5π*res^2/8) : F.rho*F.speed_unit^2*dx^2
    wtorque=wforce*dx
    wpower=wforce*(case=="reference" ? 1 : F.speed_unit)
    wp=case=="reference" ? 1 : F.rho*F.speed_unit^2
    quadrature=get(ENV,"FLOW_TRACTION","volume")
    quadrature in ("volume","face") || error("unknown stress quadrature")
    stress=quadrature=="face" ? F.face_traction! : F.traction!
    samples=40
    substeps=ceil(Int,.55res)
    dt=period/(samples*substeps)
    t=0.
    steps=0
    prev=nothing
    start=time()
    open(joinpath(dir,tag*".csv"),"w") do io
        open(joinpath(dir,tag*"-jumps.f32"),"w") do jp
            println(io,"cycles,phase,Fx,Fy,Fz,Fpx,Fpy,Fpz,Tx,Ty,Tz,power,local_drag_power,signed_drag,center_pressure_jump,max_abs_jump,step_count")
            for k in 1:beats*samples
                for j in 1:substeps
                    steps>0 && !(dt<=sim.flow.Δt[end]) && error("CFL limit below fixed timestep at $t")
                    ph,spd=F.phase_speed((steps+1)*dt/period)
                    b,_=motion(case,base,pivot,coeff,plane,ph,spd/period)
                    step!(sim,b,dt)
                    steps+=1
                    t=steps*dt
                end
                ph,spd=F.phase_speed(t/period)
                b,tangent=motion(case,base,pivot,coeff,plane,ph,spd/period)
                f=stress(buf,sim)
                fp=F.Vec(f[1:3])
                force=fp+F.Vec(f[4:6])
                torque=F.Vec(f[7:9])+F.Vec(f[10:12])
                jump=F.pressure_jump!(probes,sim).*Float32(wp)
                write(jp,jump)
                power=dot(torque,b.omega)+dot(force,b.translation)
                vals=(t/period,mod(ph,1), (wforce*force)...,(wforce*fp)...,(wtorque*torque)...,
                      wpower*power,wpower*drag_power(b),-wforce*dot(force,tangent),
                      jump[10*F.nc+4],maximum(abs,jump),steps)
                all(isfinite,vals) || error("nonfinite flow at $t")
                println(io,join(vals,','))
                if k==beats*samples-3samples÷4 && case=="fly"
                    field!(dir,tag,sim)
                end
                if k%samples==0
                    flush(io); flush(jp)
                    u=copy(sim.flow.u)
                    difference=isnothing(prev) ? NaN : sqrt(sum(abs2,u.-prev)/max(sum(abs2,u),eps()))
                    prev=u
                    @printf("%s cycle %d steps %d velocity cycle difference %.4g wall %.1fs\n",
                            tag,k÷samples,steps,difference,time()-start)
                    flush(stdout)
                end
            end
        end
    end
    divergence_check(dir,tag,sim)
end

function main(args)
    length(args)>=4 || error("usage: run_flow.jl grid.json recording.json output-dir case:span-cells:box-spans:cycles[:fly-frequency-Hz] ...")
    grid,coeff,plane=F.read_fly(args[1],args[2])
    dir=abspath(args[3]); mkpath(dir)
    println("GPU ",CUDA.name(CUDA.device())," WaterLily ",pkgversion(WaterLily)); flush(stdout)
    for job in args[4:end]
        parts=split(job,':')
        length(parts) in (4,5) || error("invalid flow case $job")
        case,s,b,n=parts[1:4]; res,box,beats=parse.(Int,(s,b,n))
        hz=length(parts)==5 ? parse(Float64,parts[5]) : nothing
        case=="fly" || isnothing(hz) || error("explicit frequencies only apply to the fly")
        println("Starting ",job); flush(stdout)
        case=="disk" ? disk!(dir,res,box,grid) : flapper!(dir,case,res,box,beats,grid,coeff,plane;fly_hz=hz)
        println("Finished ",job); flush(stdout)
        GC.gc(); CUDA.reclaim()
    end
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main(ARGS)
end
