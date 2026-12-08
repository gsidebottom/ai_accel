/* ioenergy: energy of an Apple silicon Mac, read without root.  Two independent sources:
 *
 * 1. COMPONENTS: the "Energy Model" group of IOReport (libIOReport, a private library of macOS; the
 *    counters `powermetrics` prints as CPU and GPU power).  They are Apple's per-component ESTIMATES
 *    from the chip's power model, not a measurement: they leave out the power supply's loss, the SSD,
 *    the fans and everything outside the listed components.  They update at every read, so they can
 *    split a run of milliseconds between CPU, GPU and memory.
 *       CPU Energy, GPU Energy   the processor cores and the GPU
 *       DRAM, AMCC, DCS          the memory, its controller and its interface: the energy of memory traffic
 * 2. SYSTEM: the power-management controller's telemetry (IORegistry, AppleSmartBattery,
 *    PowerTelemetryData): the DC power into the whole machine, MEASURED once a second and accumulated.
 *    The registry publishes the accumulator about once a minute, so it can only check runs of minutes.
 *
 * As a library (build/libioenergy.dylib, loaded by ioenergy.py):
 *   int         ioenergy_open(int which);       number of channels, or < 0 on failure; which = 0: the five
 *                                               channels named above (a read then costs least), 1: every
 *                                               component channel, 2: also the per-core and per-state ones
 *   const char *ioenergy_name(int i);           channel name, e.g. "GPU Energy"
 *   int         ioenergy_read(double *joules);  cumulative joules of every channel since boot
 *   int         ioenergy_system(double *out);   out[0] = cumulative system joules, out[1] = number of
 *                                               one-second samples in it, out[2] = last sample in watts
 * A caller reads before and after a piece of work and subtracts.
 *
 * As a program (build/ioenergy):
 *   ioenergy list [all]        channels, their units and their power over one second
 *   ioenergy watch [SECONDS]   power of the main channels every SECONDS (default 1) until killed; a line
 *                              "# system" whenever the system telemetry publishes new samples
 *   ioenergy run CMD ARGS...   runs CMD, prints its time and the joules of the main channels
 */
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a,
                                                          uint64_t b, uint64_t c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef desired,
                                                          CFMutableDictionaryRef *subscribed, uint64_t channel_id,
                                                          CFTypeRef b);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef sub, CFMutableDictionaryRef subscribed,
                                             CFTypeRef a);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t index);

#define MAXCH 2048
static IOReportSubscriptionRef g_sub;
static CFMutableDictionaryRef g_chans;
static int g_n = -1;
static char g_name[MAXCH][64];
static char g_unit[MAXCH][16];
static double g_scale[MAXCH];           /* joules per count */

static CFArrayRef channels_of(CFDictionaryRef s) {
    return s ? (CFArrayRef)CFDictionaryGetValue(s, CFSTR("IOReportChannels")) : NULL;
}

static double unit_scale(const char *u) {
    while (*u == ' ') u++;
    if (!strncmp(u, "mJ", 2)) return 1e-3;
    if (!strncmp(u, "uJ", 2)) return 1e-6;
    if (!strncmp(u, "nJ", 2)) return 1e-9;
    if (!strncmp(u, "J", 1)) return 1.0;
    return 0.0;                         /* not an energy channel: reported as 0 */
}

static void channel_name(CFDictionaryRef ch, char *buf, size_t n) {
    CFStringRef nm = IOReportChannelGetChannelName(ch);
    buf[0] = 0;
    if (nm) CFStringGetCString(nm, buf, (CFIndex)n, kCFStringEncodingUTF8);
}

static const char *MAIN[] = {"CPU Energy", "GPU Energy", "DRAM", "AMCC", "DCS", NULL};

static int is_main(const char *name) {
    for (int k = 0; MAIN[k]; k++) if (!strcmp(name, MAIN[k])) return 1;
    return 0;
}

int ioenergy_open(int which) {
    if (g_n >= 0) return g_n;
    CFMutableDictionaryRef want = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!want) return -1;
    if (which < 2) {                    /* subscribe to fewer channels: a read is then cheaper */
        CFArrayRef a = channels_of(want);
        if (!a) return -4;
        CFMutableArrayRef keep = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
        for (CFIndex i = 0; i < CFArrayGetCount(a); i++) {
            CFDictionaryRef ch = (CFDictionaryRef)CFArrayGetValueAtIndex(a, i);
            char nm[64];
            channel_name(ch, nm, sizeof nm);
            if (which == 0 ? is_main(nm) : !strstr(nm, "DTL") && !strstr(nm, "ACC")) CFArrayAppendValue(keep, ch);
        }
        CFDictionarySetValue(want, CFSTR("IOReportChannels"), keep);
        CFRelease(keep);
    }
    g_sub = IOReportCreateSubscription(NULL, want, &g_chans, 0, NULL);
    CFRelease(want);
    if (!g_sub || !g_chans) return -2;
    CFDictionaryRef s = IOReportCreateSamples(g_sub, g_chans, NULL);
    CFArrayRef a = channels_of(s);
    if (!a) return -3;
    int n = (int)CFArrayGetCount(a);
    if (n > MAXCH) n = MAXCH;
    for (int i = 0; i < n; i++) {
        CFDictionaryRef ch = (CFDictionaryRef)CFArrayGetValueAtIndex(a, i);
        CFStringRef un = IOReportChannelGetUnitLabel(ch);
        channel_name(ch, g_name[i], sizeof g_name[i]);
        g_unit[i][0] = 0;
        if (un) CFStringGetCString(un, g_unit[i], sizeof g_unit[i], kCFStringEncodingUTF8);
        g_scale[i] = unit_scale(g_unit[i]);
    }
    CFRelease(s);
    return g_n = n;
}

const char *ioenergy_name(int i) { return i >= 0 && i < g_n ? g_name[i] : ""; }

int ioenergy_read(double *joules) {
    if (g_n < 0) return -1;
    CFDictionaryRef s = IOReportCreateSamples(g_sub, g_chans, NULL);
    CFArrayRef a = channels_of(s);
    if (!a || CFArrayGetCount(a) < g_n) { if (s) CFRelease(s); return -3; }
    for (int i = 0; i < g_n; i++)
        joules[i] = g_scale[i] * (double)IOReportSimpleGetIntegerValue((CFDictionaryRef)CFArrayGetValueAtIndex(a, i), 0);
    CFRelease(s);
    return g_n;
}

static double dict_number(CFDictionaryRef d, CFStringRef key) {
    CFNumberRef v = (CFNumberRef)CFDictionaryGetValue(d, key);
    int64_t x = 0;
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(v, kCFNumberSInt64Type, &x);
    return (double)x;
}

int ioenergy_system(double *out) {
    static io_service_t svc;
    if (!svc) svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSmartBattery"));
    if (!svc) return -1;
    CFDictionaryRef d = (CFDictionaryRef)IORegistryEntryCreateCFProperty(svc, CFSTR("PowerTelemetryData"), NULL, 0);
    if (!d) return -2;
    if (CFGetTypeID(d) != CFDictionaryGetTypeID()) { CFRelease(d); return -3; }
    out[0] = 1e-3 * dict_number(d, CFSTR("AccumulatedSystemPowerIn"));      /* mW of one-second samples = mJ */
    out[1] = dict_number(d, CFSTR("SystemPowerInAccumulatorCount"));
    out[2] = 1e-3 * dict_number(d, CFSTR("SystemPowerIn"));
    CFRelease(d);
    return 0;
}

#ifdef IOENERGY_MAIN
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int find(const char *name) {
    for (int i = 0; i < g_n; i++) if (!strcmp(g_name[i], name)) return i;
    return -1;
}

int main(int argc, char **argv) {
    const char *cmd = argc > 1 ? argv[1] : "list";
    int n = ioenergy_open(strcmp(cmd, "list") ? 0 : argc > 2 && !strcmp(argv[2], "all") ? 2 : 1);
    if (n < 0) { fprintf(stderr, "ioenergy: cannot open the Energy Model group (%d)\n", n); return 2; }
    static double a[MAXCH], b[MAXCH];
    if (!strcmp(cmd, "list")) {
        double t0 = now(), sys[3];
        ioenergy_read(a);
        sleep(1);
        ioenergy_read(b);
        double dt = now() - t0;
        printf("# %d channels of the Energy Model group; power over %.3f s\n# channel unit cumulative_J W\n", n, dt);
        for (int i = 0; i < n; i++)
            if (g_scale[i] != 0.0) printf("%-24s %-4s %16.3f %9.4f\n", g_name[i], g_unit[i], b[i], (b[i] - a[i]) / dt);
        if (ioenergy_system(sys) == 0)
            printf("# system telemetry: %.3f J in %.0f one-second samples; last sample %.3f W\n", sys[0], sys[1], sys[2]);
        return 0;
    }
    if (!strcmp(cmd, "watch")) {
        double iv = argc > 2 ? atof(argv[2]) : 1.0, sys[3], sysp[3] = {0, 0, 0};
        printf("# seconds");
        for (int k = 0; MAIN[k]; k++) if (find(MAIN[k]) >= 0) printf("  %s_W", MAIN[k]);
        printf("  sum_W\n");
        double t0 = now(), tp = t0, comp_j = 0;      /* comp_j: component joules since the last system line */
        ioenergy_read(a);
        int have = ioenergy_system(sysp) == 0;
        for (;;) {
            usleep((useconds_t)(iv * 1e6));
            double t = now(), tot = 0;
            ioenergy_read(b);
            printf("%9.3f", t - t0);
            for (int k = 0; MAIN[k]; k++) {
                int i = find(MAIN[k]);
                if (i < 0) continue;
                printf(" %9.4f", (b[i] - a[i]) / (t - tp));
                tot += b[i] - a[i];
            }
            printf(" %9.4f\n", tot / (t - tp));
            comp_j += tot;
            if (have && ioenergy_system(sys) == 0 && sys[1] != sysp[1]) {
                printf("# system %9.3f  %.0f samples  %.3f W mean  (components since the last system line: %.3f J)\n",
                       t - t0, sys[1] - sysp[1], (sys[0] - sysp[0]) / (sys[1] - sysp[1]), comp_j);
                memcpy(sysp, sys, sizeof sysp);
                comp_j = 0;
            }
            fflush(stdout);
            memcpy(a, b, sizeof a);
            tp = t;
        }
    }
    if (!strcmp(cmd, "run") && argc > 2) {
        double t0 = now();
        ioenergy_read(a);
        pid_t p = fork();
        if (p == 0) { execvp(argv[2], argv + 2); perror(argv[2]); _exit(127); }
        int st = 0;
        waitpid(p, &st, 0);
        ioenergy_read(b);
        double dt = now() - t0, tot = 0;
        fprintf(stderr, "# ioenergy: %.3f s", dt);
        for (int k = 0; MAIN[k]; k++) {
            int i = find(MAIN[k]);
            if (i < 0) continue;
            fprintf(stderr, "; %s %.3f J (%.3f W)", MAIN[k], b[i] - a[i], (b[i] - a[i]) / dt);
            tot += b[i] - a[i];
        }
        fprintf(stderr, "; sum %.3f J (%.3f W)\n", tot, tot / dt);
        return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
    }
    fprintf(stderr, "usage: ioenergy list [all] | watch [SECONDS] | run CMD ARGS...\n");
    return 2;
}
#endif
