// Checks that parameter changes to the installed Bluebox Audio Unit hold, in a host that
// renders it and in one that has initialised it but is not rendering (a stopped transport):
//
//   - a change the host makes reaches the plugin's own state;
//   - a control dragged with the mouse in the editor reaches the host and stays. This part
//     is skipped, and says so, on a machine that cannot give the editor its OpenGL context
//     (some CI machines have none).
//
// Exits 0 when every change holds, 1 when one is lost, 2 when the unit won't open.

#import <AppKit/AppKit.h>
#import <AudioToolbox/AudioToolbox.h>
#import <AudioUnit/AUCocoaUIView.h>

#include <cstdio>
#include <map>

static std::map<AudioUnitParameterID, float> g_changed;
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

static void on_event(void *, void *, const AudioUnitEvent *e, UInt64, Float32 value)
{
  if (e->mEventType == kAudioUnitEvent_ParameterValueChange)
    g_changed[e->mArgument.mParameter.mParameterID] = value;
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

static NSView *deepest(NSView *v)
{
  while (v.subviews.count) v = v.subviews.lastObject;
  return v;
}

static bool can_open_editor()
{
  // What the editor asks for (vendor/nih_plug_egui/src/editor.rs).
  const NSOpenGLPixelFormatAttribute attrs[] = {
      NSOpenGLPFAOpenGLProfile, NSOpenGLProfileVersion3_2Core, NSOpenGLPFAColorSize, 24,
      NSOpenGLPFAAlphaSize,     8,                             NSOpenGLPFADepthSize, 24,
      NSOpenGLPFAStencilSize,   8,                             NSOpenGLPFAAccelerated,
      NSOpenGLPFADoubleBuffer,  0};
  return [[NSOpenGLPixelFormat alloc] initWithAttributes:attrs] != nil;
}

static NSView *open_editor()
{
  AudioUnitCocoaViewInfo info{};
  UInt32 size = sizeof(info);
  if (AudioUnitGetProperty(g_au, kAudioUnitProperty_CocoaUI, kAudioUnitScope_Global, 0, &info,
                           &size) != noErr)
    return nil;
  NSBundle *bundle = [NSBundle bundleWithURL:(__bridge NSURL *)info.mCocoaAUViewBundleLocation];
  Class factory = [bundle classNamed:(__bridge NSString *)info.mCocoaAUViewClass[0]];
  return [[[factory alloc] init] uiViewForAudioUnit:g_au withSize:NSZeroSize];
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

// Drags (never plain clicks, which could open a dialog) over a grid of the editor until a
// parameter moves.
static bool editor_change_holds(NSView *view, NSWindow *window)
{
  g_changed.clear();
  NSData *before = plugin_state(g_au);
  NSView *target = deepest(view);
  const NSRect area = [target convertRect:target.bounds toView:nil];
  NSDate *stop = [NSDate dateWithTimeIntervalSinceNow:60];
  for (CGFloat y = NSMaxY(area) - 120; y > area.origin.y + 60; y -= 45)
    for (CGFloat x = area.origin.x + 40; x < NSMaxX(area) - 40; x += 45)
    {
      if (!g_changed.empty() || stop.timeIntervalSinceNow < 0) break;
      auto event = [&](NSEventType type, CGFloat dy)
      {
        return [NSEvent mouseEventWithType:type
                                  location:NSMakePoint(x, y + dy)
                             modifierFlags:0
                                 timestamp:NSProcessInfo.processInfo.systemUptime
                              windowNumber:window.windowNumber
                                   context:nil
                               eventNumber:0
                                clickCount:1
                                  pressure:1];
      };
      [target mouseMoved:event(NSEventTypeMouseMoved, 0)];
      pump(0.03);
      [target mouseDown:event(NSEventTypeLeftMouseDown, 0)];
      pump(0.03);
      for (CGFloat dy : {12.0, 30.0})
      {
        [target mouseDragged:event(NSEventTypeLeftMouseDragged, dy)];
        pump(0.03);
      }
      [target mouseUp:event(NSEventTypeLeftMouseUp, 30)];
      pump(0.03);
    }
  pump(1.0);
  bool ok = !g_changed.empty() && before && ![before isEqualToData:plugin_state(g_au)];
  for (auto [param, value] : g_changed)
  {
    AudioUnitParameterValue now = 0;
    AudioUnitGetParameter(g_au, param, kAudioUnitScope_Global, 0, &now);
    printf("    parameter %u: set to %g, reads %g\n", param, value, now);
    ok = ok && now == value;
  }
  return ok;
}

int main()
{
  @autoreleasepool
  {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp finishLaunching];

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
    AUEventListenerRef listener = nullptr;
    AUEventListenerCreate(on_event, nullptr, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode, 0, 0,
                          &listener);
    for (size_t i = 0; i < count; ++i)
    {
      AudioUnitEvent e{};
      e.mEventType = kAudioUnitEvent_ParameterValueChange;
      e.mArgument.mParameter = {g_au, ids[i], kAudioUnitScope_Global, 0};
      AUEventListenerAddEventType(listener, nullptr, &e);
    }
    CFRunLoopAddTimer(CFRunLoopGetCurrent(),
                      CFRunLoopTimerCreate(nullptr, CFAbsoluteTimeGetCurrent(), 0.01, 0, 0,
                                           render_block, nullptr),
                      kCFRunLoopDefaultMode);
    printf("%zu parameters\n", count);

    NSView *view = nil;
    NSWindow *window = nil;
    if (can_open_editor())
    {
      view = open_editor();
      if (!view)
      {
        puts("the editor does not open");
        return 2;
      }
      window = [[NSWindow alloc] initWithContentRect:view.frame
                                           styleMask:NSWindowStyleMaskTitled
                                             backing:NSBackingStoreBuffered
                                               defer:NO];
      window.contentView = view;
      [window center];
      [window makeKeyAndOrderFront:nil];
      [NSApp activateIgnoringOtherApps:YES];
      pump(4.0);
    }
    else
      puts("SKIPPED: the editor's half; this machine has no OpenGL for it");

    bool ok = true;
    auto report = [&](const char *what, bool holds)
    {
      printf("%s: %s, host %s\n", holds ? "PASS" : "FAIL", what,
             g_rendering ? "rendering" : "stopped");
      ok = ok && holds;
    };
    for (bool rendering : {true, false})
    {
      g_rendering = rendering;
      pump(0.5);
      report("a change made by the host holds", host_change_holds(ids, count));
      if (view) report("a control turned in the editor holds", editor_change_holds(view, window));
    }
    return ok ? 0 : 1;
  }
}
