// Checks that a parameter change made by the host reaches the installed Bluebox Audio Unit's
// own state, in a host that renders it and in one that has initialised it but is not
// rendering (a stopped transport). The plugin takes its editor's changes through the same
// flush, but the editor itself needs an OpenGL context that CI's Macs do not have, so it is
// not driven here.
//
// Exits 0 when the change holds in both, 1 when it is lost, 2 when the unit won't open.

#import <AppKit/AppKit.h>
#import <AudioToolbox/AudioToolbox.h>

#include <cstdio>
#include <initializer_list>

static AudioUnit g_au = nullptr;
static bool g_rendering = false;
static double g_sample_time = 0;

// One block, on the main thread's timer: the plugin only needs to see render calls.
static void render_block(CFRunLoopTimerRef, void *)
{
  if (!g_rendering) return;
  static float data[2][512];
  struct
  {
    AudioBufferList list;
    AudioBuffer second;
  } buffers;
  buffers.list.mNumberBuffers = 2;
  for (int i = 0; i < 2; ++i) (&buffers.list.mBuffers[0])[i] = {1, sizeof(data[i]), data[i]};
  AudioTimeStamp time{};
  time.mFlags = kAudioTimeStampSampleTimeValid;
  time.mSampleTime = g_sample_time;
  g_sample_time += 512;
  AudioUnitRenderActionFlags flags = 0;
  const OSStatus err = AudioUnitRender(g_au, &flags, &time, 0, 512, &buffers.list);
  if (err != noErr) printf("render error %d\n", (int)err);
}

static void pump(double seconds)
{
  NSDate *end = [NSDate dateWithTimeIntervalSinceNow:seconds];
  while (NSEvent *e = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:end
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES])
    [NSApp sendEvent:e];
}

static NSData *plugin_state(AudioUnit au)
{
  CFPropertyListRef plist = nullptr;
  UInt32 size = sizeof(plist);
  if (AudioUnitGetProperty(au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &plist,
                           &size) != noErr)
    return nil;
  return ((NSDictionary *)CFBridgingRelease(plist))[@"data"];
}

static bool host_change_holds(const AudioUnitParameterID *ids, size_t count)
{
  // The first parameter that can be moved, to the far end of its range.
  for (size_t i = 0; i < count; ++i)
  {
    AudioUnitParameterInfo info{};
    UInt32 size = sizeof(info);
    AudioUnitGetProperty(g_au, kAudioUnitProperty_ParameterInfo, kAudioUnitScope_Global, ids[i],
                         &info, &size);
    if (!(info.flags & kAudioUnitParameterFlag_IsWritable)) continue;
    AudioUnitParameterValue now = 0;
    AudioUnitGetParameter(g_au, ids[i], kAudioUnitScope_Global, 0, &now);
    const float to = now > (info.minValue + info.maxValue) / 2 ? info.minValue : info.maxValue;
    NSData *before = plugin_state(g_au);
    AudioUnitSetParameter(g_au, ids[i], kAudioUnitScope_Global, 0, to, 0);
    pump(1.0);
    return before && ![before isEqualToData:plugin_state(g_au)];
  }
  return false;
}

int main()
{
  @autoreleasepool
  {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    [NSApplication sharedApplication];

    AudioComponentDescription desc{'aumu', 'Evlv', 'Blbx', 0, 0};
    AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
    if (!comp || AudioComponentInstanceNew(comp, &g_au) != noErr ||
        AudioUnitInitialize(g_au) != noErr)
    {
      puts("the Audio Unit does not open");
      return 2;
    }

    UInt32 bytes = 0;
    AudioUnitGetPropertyInfo(g_au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0,
                             &bytes, nullptr);
    NSMutableData *list = [NSMutableData dataWithLength:bytes];
    AudioUnitGetProperty(g_au, kAudioUnitProperty_ParameterList, kAudioUnitScope_Global, 0,
                         list.mutableBytes, &bytes);
    auto *ids = static_cast<const AudioUnitParameterID *>(list.bytes);
    const size_t count = bytes / sizeof(AudioUnitParameterID);
    CFRunLoopAddTimer(CFRunLoopGetCurrent(),
                      CFRunLoopTimerCreate(nullptr, CFAbsoluteTimeGetCurrent(), 0.01, 0, 0,
                                           render_block, nullptr),
                      kCFRunLoopDefaultMode);
    printf("%zu parameters\n", count);

    bool ok = true;
    for (bool rendering : {true, false})
    {
      g_rendering = rendering;
      pump(0.5);
      const bool holds = host_change_holds(ids, count);
      printf("%s: a parameter change holds, host %s\n", holds ? "PASS" : "FAIL",
             rendering ? "rendering" : "stopped");
      ok = ok && holds;
    }
    return ok ? 0 : 1;
  }
}
