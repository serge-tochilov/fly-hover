using StaticArrays, LinearAlgebra, JSON3, Test
include("../flow3d/Flow3D.jl")
const F = Flow3D
include("mechanics.jl")
include("periodic_release.jl")
include("sweep_feedback.jl")
using CUDA
include("wake_capture.jl")

@testset "Beat feedback and continuous actuator" begin
    c=SweepFeedback(deg2rad(8.),.015,.0025)
    steer_after_beat!(c,.040,-.023)
    @test c.target ≈ deg2rad(8.)
    prior=sweep_state(c,.045)
    @test 0<prior[1]<c.target && prior[2]>0
    steer_after_beat!(c,.045,-.002)
    @test c.target ≈ atan(.002/(9.80665*.015))
    @test collect(sweep_state(c,.045)) ≈ collect(prior) atol=1e-11
    steer_after_beat!(c,.050,0.)
    @test abs(sweep_state(c,.100)[1])<1e-6
    steer_after_beat!(c,.105,.030)
    @test c.target ≈ -deg2rad(8.)
end

@testset "Collocated physical air velocity and wing mask" begin
    dims=(9,10,11,3); u=zeros(Float32,dims); faces=ones(Float32,dims)
    for c in 1:3, loc in CartesianIndices(dims[1:3])
        xyz=Tuple(loc)
        u[loc,c]=xyz[c]-1.5f0-.5f0
    end
    loc=(3,5,7)
    v,open=wake_cell(u,faces,loc...)
    @test v ≈ F.speed_unit*(F.Vec(loc...).-1.5f0)
    @test open==1
    faces[3,6,7,2]=.49f0
    @test last(wake_cell(u,faces,loc...))==0
end

@testset "Fluid-side pressure stencil" begin
    p=fill(7f0,12,12,12)
    faces=ones(Float32,12,12,12,3)
    point=F.Vec(4.2f0,4.1f0,4.3f0); n=F.Vec(1f0,0f0,0f0)
    @test F.exterior_pressure(p,faces,point,n) ≈ 7f0
    p[5,5,5]=1f7; faces[5,5,5,1]=0f0
    @test F.sample_pressure(p,point)>1f5
    @test F.exterior_pressure(p,faces,point,n) ≈ 7f0
    faces.=0
    @test isnan(F.exterior_pressure(p,faces,point,n))
end

@testset "Periodic recoil" begin
    # A constant mean load changes successive beats' momentum. Only the
    # oscillatory load contributes to the within-beat launch condition.
    samples = 0:.001:1
    history = [(; t, wrench=V3(cospi(2t), 3+cospi(2t), 2.), momentum=V3(4.,5.,6.))
               for t in samples]
    expected = V3(1/(2π), 1/(2π), 6.)
    @test periodic_momenta(history, [1,length(history)], 1.25) ≈ expected atol=5e-6

    # Recover a known body velocity from the momentum of the actual anatomy,
    # including the flexible wing's moving mass.
    a = anatomy(joinpath(@__DIR__,"anatomy/body.json"), only(ARGS); wing_mass_scale=2.085/1.61)
    acceleration = fill(Z3, length(a.wm))
    wing = (; r=a.flat, v=[V3(0.,0.,2r[2]) for r in a.flat])
    q = V5(0,0,a.theta0,0,0)
    velocity = V5(8.,-4.,1.3,0.,0.)
    air = (; fw=Z3, mw=Z3, Q=zero(V5))
    target = held_momentum(balance(q,velocity,a,wing,acceleration,air.fw,air.mw,air.Q,10.))
    @test release_recoil(q,zero(V5),a,wing,acceleration,air,10.,target) ≈ velocity
end

@testset "Sweep-plane direction, wall velocity and root acceleration" begin
    a=anatomy(joinpath(@__DIR__,"anatomy/body.json"),only(ARGS))
    a=merge(a,(;plane=-90+rad2deg(a.theta0)))
    q=V5(0,0,a.theta0,0,0)
    s=(;q=V3(.4,0,0),omega=Z3,h=zeros(length(a.flat)),v=zeros(length(a.flat)))
    angle=deg2rad(8.)
    profile(t)=sweep_tilt(t,.050,.008,angle)
    @test profile(.04)==(0.,0.,0.)
    @test profile(.06)==(angle,0.,0.)
    final=wingkin(s,a,angle)
    @test pitchrot(a.theta0)*final.W*EX ≈ V3(sin(angle),0,cos(angle)) atol=1e-12
    fluid_frame,_=F.frame_from_angles(s.q,(0.,0.,0.),a.plane+rad2deg(angle))
    @test Matrix(fluid_frame) ≈ final.W atol=2e-7
    function state_at(t)
        tilt,rate,_=profile(t)
        wingkin(s,a,tilt,rate)
    end
    time=.053; dt=1e-6
    before,mid,after=state_at.((time-dt,time,time+dt))
    @test maximum(norm.((after.r-before.r)/(2dt)-mid.v))<1e-8
    _,rate,accel=profile(time)
    static=baseload(q,zero(q),zero(q),a,mid)
    dynamic=baseload(q,zero(q),zero(q),a,mid,rate,accel)
    acceleration=(after.r-2mid.r+before.r)/dt^2
    expected=[-a.wm[i]*(mid.W'*acceleration[i])[3] for i in eachindex(a.wm)]
    @test dynamic[4:end]-static[4:end] ≈ expected rtol=3e-6
end
