from emotion_assistant.camera_devices import directshow_devices
from emotion_assistant.capture import capture_block_start, input_capture_format


def test_directshow_indices_match_camera_backend_and_label_software_source():
    output = ('"USB camera" (video)\n'
              '  Alternative name "@device_pnp_usb"\n'
              '"Microphone" (audio)\n'
              '  Alternative name "@device_cm_audio"\n'
              '"Virtual capture" (video)\n'
              '  Alternative name "@device_sw_virtual"\n')
    assert directshow_devices(output) == [
        {"index": 0, "name": "USB camera", "virtual": False, "id": "@device_pnp_usb"},
        {"index": 1, "name": "Virtual capture", "virtual": True, "id": "@device_sw_virtual"},
    ]


def test_kernel_streaming_input_keeps_the_device_integer_pcm():
    assert input_capture_format({"max_input_channels": 2}, "Windows WDM-KS") == (2, "int16", 32768.)
    assert input_capture_format({"max_input_channels": 1}, "Windows WDM-KS") == (1, "int16", 32768.)
    assert input_capture_format({"max_input_channels": 2}, "Windows WASAPI") == (1, "float32", 1.)


def test_unreliable_adc_clock_uses_sample_position_across_burst_callbacks():
    frames, rate = 1411, 44100
    first = capture_block_start(1., 455., 3238., frames, rate, None, trust_adc=False)
    next_sample = first + frames / rate
    assert first == 1. - frames / rate
    assert capture_block_start(1.001, 455., 3238., frames, rate, next_sample, trust_adc=False) == next_sample
    assert capture_block_start(1.001, 455., 3238., frames, rate, next_sample, trust_adc=True) == next_sample
    assert capture_block_start(2., 100., 101., frames, rate, next_sample, trust_adc=True) == 1.
