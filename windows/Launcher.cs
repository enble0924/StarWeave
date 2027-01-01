// Desktop launcher, .NET Framework 4.8 / Windows x64. No elevated rights.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

[assembly: AssemblyTitle("StarWeave")]
[assembly: AssemblyProduct("StarWeave")]
[assembly: AssemblyVersion("0.14.1.0")]
[assembly: AssemblyFileVersion("0.14.1.0")]

class FileSpec {
    public string Kind, Name, Digest;
    public long Size;
    public Uri Url;
}

class Launcher {
    internal static readonly string Root = Path.GetFullPath(AppDomain.CurrentDomain.BaseDirectory);
    internal static readonly string Runtime = Path.Combine(Root,"runtime");
    static readonly string Python = Path.Combine(Runtime, "pythonw.exe");
    static readonly string Stamp = Path.Combine(Runtime, ".starweave-verified");
    static string LockId;
    internal static long Total;
    internal static List<FileSpec> Items = new List<FileSpec>();

    static string Hash(Stream input) {
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(input)).Replace("-", "").ToLowerInvariant();
    }

    static void ReadLock() {
        byte[] bytes;
        using (var s = Assembly.GetExecutingAssembly().GetManifestResourceStream("packages"))
        using (var b = new MemoryStream()) {
            s.CopyTo(b);
            bytes = b.ToArray();
            b.Position = 0;
            LockId = Hash(b);
        }
        using (var f = File.OpenRead(Path.Combine(Root, "runtime.lock.tsv")))
            if (Hash(f) != LockId) throw new InvalidDataException("설치 목록이 변경되었습니다. MSI를 복구하세요.");
        foreach (string line in Encoding.UTF8.GetString(bytes).Split('\n')) {
            if (line.Trim() == "") continue;
            var v = line.TrimEnd('\r').Split('\t');
            var it = new FileSpec {Kind=v[0], Name=v[1], Size=long.Parse(v[2]), Digest=v[3], Url=new Uri(v[4])};
            var host = it.Kind == "python" ? "www.python.org" :
                       it.Kind == "wheel" ? "files.pythonhosted.org" :
                       it.Kind == "tetra3" ? "codeload.github.com" : "";
            if (it.Url.Scheme!="https" || it.Url.Host!=host || it.Url.UserInfo!="" || !it.Url.IsDefaultPort ||
                it.Size<=0 || it.Digest.Length!=64 || it.Name!=Path.GetFileName(it.Name))
                throw new InvalidDataException("설치 목록 형식이 잘못되었습니다.");
            Items.Add(it);
            Total += it.Size;
        }
        if (Items.Count==0) throw new InvalidDataException("설치 목록이 비어 있습니다.");
    }

    static void Download(FileSpec f, string path, Action<long> progress, CancellationToken ct) {
        for (int attempt=0; ; attempt++) {
            ct.ThrowIfCancellationRequested();
            var req=(HttpWebRequest)WebRequest.Create(f.Url);
            req.Timeout=35000;
            req.ReadWriteTimeout=60000;
            req.AllowAutoRedirect=false;
            req.UserAgent="StarWeave/0.14.1 (Windows x64)";
            try {
                using (ct.Register(req.Abort))
                using (var response=(HttpWebResponse)req.GetResponse())
                using (var input=response.GetResponseStream())
                using (var output=new FileStream(path,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None)) {
                    if (response.StatusCode!=HttpStatusCode.OK ||
                        (response.ContentLength>=0 && response.ContentLength!=f.Size))
                        throw new InvalidDataException("서버가 제공한 파일의 크기가 다릅니다.");
                    var buf=new byte[131072];
                    int n;
                    long total=0;
                    var time=Stopwatch.StartNew();
                    while ((n=input.Read(buf,0,buf.Length))>0) {
                        ct.ThrowIfCancellationRequested();
                        total+=n;
                        if (total>f.Size) throw new InvalidDataException("예상한 크기를 초과했습니다.");
                        output.Write(buf,0,n);
                        if (time.ElapsedMilliseconds>=120) { progress(total); time.Restart(); }
                    }
                    if (total!=f.Size) throw new InvalidDataException("파일이 모두 전송되지 않았습니다.");
                    output.Position=0;
                    if (Hash(output)!=f.Digest) throw new InvalidDataException("SHA-256 검증에 실패했습니다.");
                    progress(total);
                }
                return;
            } catch(WebException) {
                ct.ThrowIfCancellationRequested();
                if(attempt>=2) throw;
                if (File.Exists(path)) File.Delete(path);
                Thread.Sleep(800*(attempt+1));
            }
        }
    }

    static void Unpack(FileSpec f, string path, string dest, CancellationToken ct) {
        string site=Path.Combine(dest,@"Lib\site-packages");
        string prefix="tetra3-"+f.Url.Segments[f.Url.Segments.Length-1]+"/";
        int tetraCount=0;
        using (var z=ZipFile.OpenRead(path)) {
            foreach (var entry in z.Entries) {
                ct.ThrowIfCancellationRequested();
                if (entry.Name.Length==0) continue;
                string name=entry.FullName;
                if (f.Kind=="tetra3") {
                    if (!name.StartsWith(prefix,StringComparison.Ordinal)) continue;
                    name=name.Substring(prefix.Length);
                    if (name=="LICENSE.txt") name="tetra3/LICENSE.txt";
                    else if (name!="tetra3/__init__.py" && name!="tetra3/tetra3.py" &&
                             name!="tetra3/data/default_database.npz") continue;
                    tetraCount++;
                }
                string root=f.Kind=="python" ? dest : site;
                string file=Path.GetFullPath(Path.Combine(root,name.Replace('/','\\')));
                if (name.IndexOf(':')>=0 || !file.StartsWith(root+"\\",StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("허용되지 않은 압축 파일 경로입니다.");
                Directory.CreateDirectory(Path.GetDirectoryName(file));
                entry.ExtractToFile(file,false);
            }
        }
        if (f.Kind=="tetra3" && tetraCount!=4) throw new InvalidDataException("별 목록이 완전하지 않습니다.");
    }

    static bool Ready() {
        return File.Exists(Stamp) && File.ReadAllText(Stamp).Trim()==LockId &&
            File.Exists(Python) && File.Exists(Path.Combine(Runtime,@"Lib\site-packages\PySide6\QtWidgets.pyd")) &&
            File.Exists(Path.Combine(Runtime,@"Lib\site-packages\tetra3\data\default_database.npz"));
    }

    static int Launch(string mode, string report) {
        string args="-I -B -X utf8 \""+Path.Combine(Root,"app.py")+"\"";
        if (report!=null) args+=" --self-test \""+report+"\"";
        else if(mode=="--background" || mode=="--develop" || mode=="--restore" ||
                mode=="--photometry" || mode=="--finish") args+=" "+mode;
        var info=new ProcessStartInfo(Python,args) {WorkingDirectory=Root,UseShellExecute=false,CreateNoWindow=true};
        info.EnvironmentVariables["PATH"]=Path.Combine(Runtime,@"Lib\site-packages\PySide6")+";"+Runtime+";"+
            Environment.SystemDirectory+";"+Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        info.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="2";
        using(var proc=Process.Start(info)) {
            if (report==null) return 0;
            if (!proc.WaitForExit(180000)) throw new TimeoutException("실행 확인이 지연되었습니다. 잠시 후 다시 시도하세요.");
            return proc.ExitCode;
        }
    }

    internal static void Prepare(Action<string,long> progress, CancellationToken ct) {
        if (Ready()) return;
        if (Directory.Exists(Runtime)) {
            if ((File.GetAttributes(Runtime)&FileAttributes.ReparsePoint)!=0 ||
                Directory.GetFileSystemEntries(Runtime).Length!=0)
                throw new IOException("이전 실행 환경이 남아 있습니다. 앱을 닫고 Windows 설정에서 제거 후 다시 설치하세요. 수정한 파일은 따로 보관하세요.");
            Directory.Delete(Runtime);
        }
        if (new DriveInfo(Path.GetPathRoot(Root)).AvailableFreeSpace<1100000000L)
            throw new IOException("설치 드라이브에서 여유 공간을 1.1 GB 이상 확보하세요.");
        string stage=Path.Combine(Root,".sw-"+Guid.NewGuid().ToString("N").Substring(0,10));
        string temp=Path.Combine(stage,"download.part");
        string report=Path.Combine(Runtime,"check-"+Guid.NewGuid().ToString("N")+".json");
        bool moved=false;
        Directory.CreateDirectory(stage);
        long done=0;
        string label="실행 환경";
        try {
            foreach(var f in Items) {
                label=f.Kind=="tetra3" ? "ESA 별 목록" : f.Name.Split('-')[0];
                progress(label+" 다운로드",done);
                Download(f,temp,n=>progress(label+" 다운로드",done+n),ct);
                ct.ThrowIfCancellationRequested();
                done+=f.Size;
                progress(label+" 압축 풀기",done);
                Unpack(f,temp,stage,ct);
                File.Delete(temp);
            }
            File.WriteAllText(Path.Combine(stage,"python314._pth"),
                "python314.zip\r\n.\r\nLib\\site-packages\r\n..\r\n",Encoding.ASCII);
            ct.ThrowIfCancellationRequested();
            Directory.Move(stage,Runtime);
            moved=true;
            label="실행 검사";
            progress("편집 창과 FITS · TIFF, 별 목록 확인",Total);
            if(Launch("",report)!=0 || !File.Exists(report)) {
                string error=File.Exists(report)?File.ReadAllText(report):"";
                if(error.Length>350) error=error.Substring(error.Length-350);
                throw new InvalidDataException("실행 검사에 실패했습니다.\n"+error);
            }
            File.Delete(report);
            ct.ThrowIfCancellationRequested();
            File.WriteAllText(Stamp,LockId,Encoding.ASCII);
        } catch (Exception ex) {
            string tempDir=moved ? Runtime : stage;
            if (Directory.Exists(tempDir) && (File.GetAttributes(tempDir)&FileAttributes.ReparsePoint)==0) {
                // Only the directory created by this attempt, never an older installation.
                Directory.Delete(tempDir,true);
            }
            ct.ThrowIfCancellationRequested();
            throw new Exception(label+" 단계에서 중단되었습니다.\n"+ex.Message,ex);
        }
    }

    [STAThread]
    static int Main(string[] args) {
        bool test=args.Length==2 && args[0]=="--self-test";
        string report=test?Path.GetFullPath(args[1]):null;
        try {
            if(test && (File.Exists(report) || !report.EndsWith(".json",StringComparison.OrdinalIgnoreCase)))
                return 3;
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
            ReadLock();
            using(var gate=new Mutex(false,@"Local\StarWeaveSetup-"+LockId.Substring(0,16))) {
                bool entered;
                try {entered=gate.WaitOne(0);} catch (AbandonedMutexException) {entered=true;}
                if(!entered) throw new IOException("다른 창에서 실행을 준비하고 있습니다. 잠시 후 다시 열어 주세요.");
                try {
                    if (!Ready()) {
                        if(test) Prepare((label,done)=>{},CancellationToken.None);
                        else using(var w=new Welcome()) {
                            if(w.ShowDialog()!=DialogResult.OK) return 0;
                        }
                    }
                } finally {gate.ReleaseMutex();}
            }
            return Launch(args.Length==0?"":args[0],report);
        } catch(Exception ex) {
            if (test) {
                if (!File.Exists(report+".log"))
                    using(var f=new StreamWriter(new FileStream(report+".log",FileMode.CreateNew))) f.WriteLine(ex);
            } else MessageBox.Show(ex.Message,"StarWeave",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
