include("freeflight.jl")
include("bilateral_mechanics.jl")
using Test

@testset "Free spatial momentum under an asymmetric wing wrench" begin
    a=anatomy(joinpath(@__DIR__,"anatomy/body.json"),joinpath(ARGS[1],"grid.json"))
    trimmed=forward_com(a,.10)
    @test trimmed.wm == a.wm && trimmed.hinge == a.hinge
    for group in a.trunk_groups
        @test sum(p.m for p in trimmed.points[group]) ≈ sum(p.m for p in a.points[group])
    end
    @test all(p.m>0 for p in trimmed.points)
    @test all(p.r==q.r for (p,q) in zip(trimmed.points,a.points))
    @test sum((q.m-p.m)*p.r for (p,q) in zip(a.points,trimmed.points))/a.total ≈ .1MM*EX atol=1e-13
    n=length(a.wm); z=fill(Z3,n)
    fixed=(;q=[.2,.1,-.4],omega=zeros(3),h=zeros(n),v=zeros(n))
    ws=(wingkin(fixed,a),wingkin(merge(fixed,(;q=[-.1,.15,.5])),a))
    b=FreeBody(V3(.0003,-.0002,.0001),rotate3(V3(.2,.1,.3)),V2(.002,-.001),.04,V9(10,-8,12,24,-12,5,.2,-.4,.8))
    forces=(V3(2e-6,3e-6,7e-6),V3(-.4e-6,1.5e-6,-1e-6))
    moments=(V3(1e-9,2e-9,-3e-9),V3(-1e-9,.5e-9,2e-9))
    air=ntuple(i->(;force=forces[i],moment=moments[i]),2)
    measure_body(b)=body_balance(b,a,ws,(z,z),air,zero(V9),10.)
    initial=measure_body(b)
    δ=1e-9
    after=measure_body(advance_body(b,initial.acc,δ))
    root(i)=material(b,HAND[i]*a.hinge,1.,false,Z3,Z3,a.joint).x
    expected_force=sum(forces)+a.total*GRAV
    expected_torque=sum(moments)+sum(cross(root(i),forces[i]) for i in 1:2)+cross(initial.com,a.total*GRAV)
    @test (after.P-initial.P)/δ ≈ expected_force rtol=2e-5
    @test (after.L-initial.L)/δ ≈ expected_torque rtol=2e-5
    @test all(abs.(angular(initial.acc)).>1)
    @test initial.acc[7] != initial.acc[8]
    # Angular vectors have an additional sign under reflection. The projected
    # moment from a material force must agree with the direct material cross product.
    r=V3(.4,.8,-.3); f=V3(.7,-.1,.5)
    for H in HAND
        A=b.R*H*ws[1].W
        @test det(A)*A'*cross(A*r,A*f) ≈ cross(r,f)
    end
end
