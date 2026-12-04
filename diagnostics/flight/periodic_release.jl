# A held body has zero instantaneous velocity at every phase. A hovering body
# oscillates within a beat. Initialize that recoil from the *previous held
# beat* without changing the wing state, fluid state, or any post-release force.
function held_momentum(b)
    H=b.L-dot(turn(b.xcom),b.P)
    V3(b.P[1],b.P[3],H)
end

function held_wrench(q,b,air)
    fb=V3(air.Q[1],0.,air.Q[2])/MM
    force=2air.fw+fb
    torque=air.Q[3]-dot(turn(b.xcom-MM*(q[1]*EX+q[2]*EZ)),fb)
    V3(force[1],force[3],torque)
end

function periodic_momenta(history, crossings, release)
    length(crossings)>=2 || error("periodic release requires a complete held beat")
    a,b=crossings[end-1:end]
    rows=history[a:b]
    t=[r.t for r in rows]; period=t[end]-t[1]
    function average(x)
        sum((t[i+1]-t[i])*(x[i]+x[i+1])/2 for i in 1:length(t)-1)/period
    end
    force=[r.wrench for r in rows]; meanforce=average(force)
    impulse=[Z3]
    for i in 2:length(t)
        push!(impulse,impulse[end]+(t[i]-t[i-1])*((force[i]+force[i-1])/2-meanforce))
    end
    phase_time=t[1]+mod(release-t[end],period)
    i=clamp(searchsortedlast(t,phase_time),1,length(t)-1)
    fraction=(phase_time-t[i])/(t[i+1]-t[i])
    target=(1-fraction)*impulse[i]+fraction*impulse[i+1]-average(impulse)
    target+EZ*average([r.momentum for r in rows])[3]
end

function release_recoil(q,v,a,w,wing_a,air,K,target)
    function momentum(velocity)
        held_momentum(balance(q,velocity,a,w,wing_a,air.fw,air.mw,air.Q,K;centered=true))
    end
    current=momentum(v)
    increments=(V5(1,0,0,0,0),V5(0,1,0,0,0),V5(0,0,1,0,0))
    jac=hcat((momentum(v+dv)-current for dv in increments)...)
    delta=jac\(target-current)
    released=v+V5(delta[1],delta[2],delta[3],0.,0.)
    all(isfinite,released) && isapprox(momentum(released),target;rtol=1e-8,atol=1e-21) ||
        error("periodic momentum initialization failed")
    released
end
