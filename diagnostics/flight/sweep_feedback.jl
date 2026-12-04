# A completed wingbeat changes the commanded angle. The moving assembly keeps
# its angle, angular velocity and acceleration continuous across each change.
mutable struct SweepFeedback
    time::Float64
    angle::Float64
    rate::Float64
    acceleration::Float64
    target::Float64
    limit::Float64
    braking_time::Float64
    actuator_time::Float64
    last_vx::Float64
end

function SweepFeedback(limit,braking_time,actuator_time)
    0<limit<π/2 && braking_time>0 && actuator_time>0 || error("invalid sweep controller")
    SweepFeedback(0.,0.,0.,0.,0.,limit,braking_time,actuator_time,0.)
end

function sweep_state(c::SweepFeedback,t)
    dt=t-c.time
    dt>=-1e-12 || error("sweep actuator cannot run backward")
    a=c.angle-c.target; k=1/c.actuator_time
    b=c.rate+k*a; h=(c.acceleration+2k*b-k^2*a)/2
    p=a+dt*(b+dt*h); v=b+2dt*h; decay=exp(-k*dt)
    (c.target+p*decay,(v-k*p)*decay,(2h-2k*v+k^2*p)*decay)
end

function steer_after_beat!(c,t,vx)
    c.angle,c.rate,c.acceleration=sweep_state(c,t)
    c.time=t; c.last_vx=vx
    # Support weight while braking over the requested time. Positive tilt
    # lowers the front edge of the plane when fore–aft velocity is negative.
    c.target=clamp(atan(-vx/(9.80665*c.braking_time)),-c.limit,c.limit)
end
