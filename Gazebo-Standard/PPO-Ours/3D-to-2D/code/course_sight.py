"""Shared camera-to-body visibility for current tracking rewards and metrics."""
import math
from scene import CAMERA_Z_OFFSET_M, CAMERA_PITCH_RAD, CAMERA_HFOV_RAD, RGB_SIZE

def body_xy(dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c*dx + s*dy, -s*dx + c*dy


# SDF chassis visual 'body' is centred at (0,0,0.095) in the target frame.
BODY_Z = .095
TRACK_RADIUS_M = .70
RANGE_METRIC = "horizontal_distance_clear_v2"
C,S=math.cos(CAMERA_PITCH_RAD),math.sin(CAMERA_PITCH_RAD)
TAN=math.tan(CAMERA_HFOV_RAD/2)

def camera_visibility(info,blocks):
    # Obstruction and field of view are independent. Leaving the image cannot
    # remove a frame from the evaluation denominator.
    start=(float(info['x']),float(info['y']),float(info['z'])+CAMERA_Z_OFFSET_M)
    end=(float(info['target_x']),float(info['target_y']),float(info['target_z'])+BODY_Z)
    # Deliberately no in-view, validity or portal-membership filter on the denominator.
    clear = not any(b.blocks_ray(start,end) for b in blocks)
    x,y,z=(b-a for a,b in zip(start,end))
    # Pre-yaw archives have no yaw column and always flew with yaw zero.
    x,y=body_xy(x,y,float(info.get('yaw',0.0)))
    depth=x*C-z*S
    inside=depth>0 and abs(y)<=depth*TAN and abs(x*S+z*C)<=depth*TAN*RGB_SIZE[1]/RGB_SIZE[0]
    return clear, bool(inside)


def sight(info,blocks):
    clear,inside = camera_visibility(info,blocks)
    if not clear:
        return False,False,False
    failed=info['failed'] in ('True',True)
    error = float(info['tracking_error_m'])
    return True, bool(inside), bool(inside and not failed and error <= TRACK_RADIUS_M)
