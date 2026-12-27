"""Discover macOS cameras in the same order as OpenCV's AVFoundation backend."""

from __future__ import annotations

import ctypes as ct
import platform
from dataclasses import dataclass
from functools import cmp_to_key


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str
    unique_id: str
    iphone: bool = False
    dji: bool = False


def list_cameras() -> list[CameraDevice]:
    if platform.system() != "Darwin":
        return []

    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    av = ct.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    ct.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")

    objc.objc_getClass.argtypes = [ct.c_char_p]
    objc.objc_getClass.restype = ct.c_void_p
    objc.sel_registerName.argtypes = [ct.c_char_p]
    objc.sel_registerName.restype = ct.c_void_p
    address = ct.cast(objc.objc_msgSend, ct.c_void_p).value

    def send(obj, selector, *args, restype=ct.c_void_p, argtypes=()):
        if not obj:
            return None
        fn = ct.CFUNCTYPE(restype, ct.c_void_p, ct.c_void_p, *argtypes)(address)
        return fn(obj, objc.sel_registerName(selector.encode()), *args)

    def string(obj) -> str:
        if not obj:
            return ""
        value = send(obj, "UTF8String", restype=ct.c_char_p)
        return value.decode("utf-8", errors="replace") if value else ""

    pool = send(send(objc.objc_getClass(b"NSAutoreleasePool"), "alloc"), "init")
    try:
        cls = objc.objc_getClass(b"AVCaptureDevice")
        devices = []
        for media in (b"AVMediaTypeVideo", b"AVMediaTypeMuxed"):
            media_type = ct.c_void_p.in_dll(av, media.decode()).value
            array = send(cls, "devicesWithMediaType:", media_type, argtypes=(ct.c_void_p,))
            count = send(array, "count", restype=ct.c_ulong) if array else 0
            for i in range(count):
                device = send(array, "objectAtIndex:", i, argtypes=(ct.c_ulong,))
                name = string(send(device, "localizedName"))
                uid_obj = send(device, "uniqueID")
                uid = string(uid_obj)
                model = string(send(device, "modelID"))
                kind = string(send(device, "deviceType"))
                continuity = False
                selector = objc.sel_registerName(b"isContinuityCamera")
                responds = send(
                    device, "respondsToSelector:", selector,
                    restype=ct.c_bool, argtypes=(ct.c_void_p,),
                )
                if responds:
                    continuity = bool(send(device, "isContinuityCamera", restype=ct.c_bool))
                description = f"{name} {model} {kind}".lower()
                desk = "desk view" in description or "deskview" in description
                iphone = not desk and (
                    "iphone" in description
                    or (continuity and "ipad" not in description)
                )
                # DJI Action cameras can appear under the generic name "UVC Camera".
                dji = not iphone and not desk and (
                    any(word in description for word in ("dji", "osmo action", "vendorid_11427"))
                    or uid.lower().endswith("2ca30021")
                )
                devices.append((name, uid, iphone, uid_obj, dji))

        def compare(a, b):
            result = send(
                a[3], "compare:", b[3],
                restype=ct.c_long, argtypes=(ct.c_void_p,),
            )
            return (result > 0) - (result < 0)

        devices.sort(key=cmp_to_key(compare))
        return [
            CameraDevice(i, name, uid, iphone, dji)
            for i, (name, uid, iphone, _, dji) in enumerate(devices)
        ]
    finally:
        if pool:
            send(pool, "drain", restype=None)


def find_iphone() -> CameraDevice | None:
    return next((camera for camera in list_cameras() if camera.iphone), None)
