// Darken Dungeon launcher.
// Runs the bundled Python *inside this process* (python312.dll + Py_Main) on data\main.py, so that the
// exports below are seen by the graphics drivers: on laptops with switchable graphics they make the game
// run on the dedicated NVIDIA / AMD GPU instead of the integrated one. It also records "High performance"
// in Windows' own per-app graphics preference. The launcher's file name picks the mode.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <wchar.h>

__declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;          // NVIDIA Optimus: use the dGPU
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;     // AMD switchable graphics: same

typedef int (*PyMainFn)(int, wchar_t **);

static int has(const wchar_t *s, const wchar_t *sub) {
    wchar_t a[MAX_PATH], b[64];
    wcsncpy(a, s, MAX_PATH - 1); a[MAX_PATH - 1] = 0;
    wcsncpy(b, sub, 63); b[63] = 0;
    _wcslwr(a); _wcslwr(b);
    return wcsstr(a, b) != NULL;
}

static void prefer_dgpu(const wchar_t *exe) {
    // Windows Settings > Display > Graphics: "High performance" for this program
    HKEY k;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, L"Software\\Microsoft\\DirectX\\UserGpuPreferences", 0, NULL, 0,
                        KEY_SET_VALUE | KEY_QUERY_VALUE, NULL, &k, NULL) == ERROR_SUCCESS) {
        const wchar_t *v = L"GpuPreference=2;";
        RegSetValueExW(k, exe, 0, REG_SZ, (const BYTE *)v, (DWORD)((wcslen(v) + 1) * sizeof(wchar_t)));
        RegCloseKey(k);
    }
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR cmd, int show) {
    wchar_t exe[MAX_PATH], dir[MAX_PATH], data[MAX_PATH], pyd[MAX_PATH], py[MAX_PATH], dll[MAX_PATH], log[MAX_PATH];
    GetModuleFileNameW(NULL, exe, MAX_PATH);
    prefer_dgpu(exe);
    wcscpy(dir, exe);
    wchar_t *slash = wcsrchr(dir, L'\\');
    const wchar_t *name = slash ? slash + 1 : exe;
    if (slash) *slash = 0;
    swprintf(data, MAX_PATH, L"%ls\\data", dir);
    swprintf(pyd, MAX_PATH, L"%ls\\python", data);
    swprintf(py, MAX_PATH, L"%ls\\pythonw.exe", pyd);
    if (GetFileAttributesW(py) == INVALID_FILE_ATTRIBUTES) {      // the test-mode launchers sit one folder down
        wchar_t *up = wcsrchr(dir, L'\\');
        if (up) *up = 0;
        swprintf(data, MAX_PATH, L"%ls\\data", dir);
        swprintf(pyd, MAX_PATH, L"%ls\\python", data);
        swprintf(py, MAX_PATH, L"%ls\\pythonw.exe", pyd);
    }
    if (GetFileAttributesW(py) == INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(NULL, L"The game files are missing.\n\nUnzip the whole Darken Dungeon folder first, then run Darken Dungeon.exe from inside it "
                          L"(don't run it from inside the zip, and keep the 'data' folder next to it).",
                    L"Darken Dungeon", MB_ICONERROR);
        return 1;
    }
    const wchar_t *modes[6]; int nm = 0;
    if (has(name, L"windowed")) modes[nm++] = L"--windowed";
    if (has(name, L"no monster")) modes[nm++] = L"--no-monster";
    if (has(name, L"arena")) modes[nm++] = L"--arena";
    if (has(name, L"chapters")) modes[nm++] = L"--chapters";
    if (has(name, L"showcase")) modes[nm++] = L"--showcase";

    int code = -1;
    swprintf(dll, MAX_PATH, L"%ls\\python312.dll", pyd);
    SetCurrentDirectoryW(data);
    SetEnvironmentVariableW(L"PYTHONHOME", pyd);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetDllDirectoryW(pyd);
    HMODULE lib = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    PyMainFn pymain = lib ? (PyMainFn)GetProcAddress(lib, "Py_Main") : NULL;
    if (pymain) {
        int extra = 0;
        wchar_t **cl = CommandLineToArgvW(GetCommandLineW(), &extra);
        wchar_t *argv[48]; int argc = 0;
        argv[argc++] = py;
        argv[argc++] = L"-X"; argv[argc++] = L"utf8";
        argv[argc++] = L"main.py";
        for (int i = 0; i < nm; i++) argv[argc++] = (wchar_t *)modes[i];
        for (int i = 1; cl && i < extra && argc < 46; i++) argv[argc++] = cl[i];
        argv[argc] = NULL;
        code = pymain(argc, argv);
    } else {
        // fall back to the separate interpreter (works everywhere, but may land on the integrated GPU)
        wchar_t line[2048], args[128] = L"";
        for (int i = 0; i < nm; i++) { wcscat(args, L" "); wcscat(args, modes[i]); }
        swprintf(line, 2048, L"\"%ls\" -X utf8 main.py%ls %ls", py, args, cmd ? cmd : L"");
        STARTUPINFOW si = { sizeof(si) };
        PROCESS_INFORMATION pi;
        if (!CreateProcessW(py, line, NULL, NULL, FALSE, 0, NULL, data, &si, &pi)) {
            MessageBoxW(NULL, L"Could not start the game.", L"Darken Dungeon", MB_ICONERROR);
            return 1;
        }
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD c = 0;
        GetExitCodeProcess(pi.hProcess, &c);
        CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
        code = (int)c;
    }
    if (code != 0) {
        swprintf(log, MAX_PATH, L"%ls\\error_log.txt", data);
        wchar_t msg[1024];
        swprintf(msg, 1024, L"The game closed because of an error.\n\nDetails were saved to:\n%ls\n\n"
                            L"If the screen was black or it closed straight away, your graphics driver may not support OpenGL 3.3: "
                            L"try updating it, or try \"Darken Dungeon (windowed).exe\".", log);
        MessageBoxW(NULL, msg, L"Darken Dungeon", MB_ICONWARNING);
    }
    return code;
}
