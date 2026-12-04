include("freeflight.jl")
include("bilateral_mechanics.jl")

# The recipient wing and body are stationary in all three experiments. A
# smooth, prescribed vertical translation of only the donor tests transport
# through the fluid independently of mechanical coupling through the thorax.
function interaction_control(solid,out;res=24)
    grid,coeff,plane=F.read_fly(joinpath(solid,"grid.json"),joinpath(@__DIR__,"../../data/recording.json"))
    a=anatomy(joinpath(@__DIR__,"anatomy/body.json"),joinpath(solid,"grid.json"))
    n=4res; dx=F.span_m/res; pivot=F.Vec(n/2,n/2,n/2); scale=F.rho*F.speed_unit^2*dx^2
    W=F.ident; buf=CUDA.zeros(Float32,12+F.nodes)
    function response(donor)
        bases=ntuple(2) do side
            H=HAND[side]
            F.Wing(pivot+F.Vec(H*a.hinge/dx),F.Mat(H*W),F.origin,F.origin,Float32(res),
                   (1f0+sqrt(3f0))/2,false,F.planform("fly",res,grid),nothing)
        end
        sim=Simulation((n,n,n),(0f0,0f0,0f0),Float32(res);U=1f0,ν=Float32(F.air_nu/(dx*F.speed_unit)),
                       Δt=.1f0,body=WingPair(bases...),ϵ=.5f0,T=Float32,mem=CuArray)
        peaks=zeros(2); impulse=zeros(2)
        dt=1e-5
        for i in 1:100
            phase=2π*i/100
            ws=ntuple(2) do side
                b=bases[side]
                side!=donor && return b
                dz=.00012*(1-cos(phase))/2; vz=.00012π/.001*sin(phase)
                F.pose(b,b.frame,F.origin;root=b.root+F.Vec(0,0,dz/dx),translation=F.Vec(0,0,vz/F.speed_unit))
            end
            step!(sim,WingPair(ws...),dt*F.speed_unit/dx)
            for j in 1:2
                f=F.face_traction!(buf,sim;wing=ws[j],exterior=true)
                z=scale*(f[3]+f[6])
                peaks[j]=max(peaks[j],abs(z)); impulse[j]+=abs(z)*dt
            end
        end
        (;peak_vertical_N=peaks,absolute_vertical_impulse_Ns=impulse)
    end
    still=response(0); left=response(1); right=response(2)
    maximum(still.peak_vertical_N)<1e-12 || error("stationary control has spurious traction")
    min(left.peak_vertical_N[2],right.peak_vertical_N[1])>10max(maximum(still.peak_vertical_N),1e-12) || error("no measurable cross-wing response")
    result=(;res,control=still,left_moved=left,right_moved=right)
    write(out,JSON3.write(result)); println(result)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && interaction_control(ARGS[1],ARGS[2])
