using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using System.Reflection;

sealed class Welcome : Form {
    readonly Label state, count;
    readonly Button start, stop;
    readonly ProgressBar bar;
    CancellationTokenSource token;
    static readonly Color Mint=Color.FromArgb(118,222,206);
    static readonly Color Ink=Color.FromArgb(13,20,33);
    Label TextAt(string text, int x, int y, int width, int height, float pt, Color color, bool bold=false) {
        var l=new Label {Text=text,Location=new Point(x,y),Size=new Size(width,height),
            ForeColor=color,Font=new Font("Malgun Gothic",pt,bold?FontStyle.Bold:FontStyle.Regular)};
        Controls.Add(l);
        return l;
    }
    Button ActionAt(string text,int x,int width,bool primary) {
        var b=new Button{Text=text,Location=new Point(x,309),Size=new Size(width,40),
            BackColor=primary?Mint:Color.FromArgb(34,49,72),ForeColor=primary?Ink:Color.White,
            FlatStyle=FlatStyle.Flat,Cursor=Cursors.Hand};
        b.FlatAppearance.BorderSize=0;
        Controls.Add(b);
        return b;
    }
    public Welcome() {
        SuspendLayout();
        AutoScaleDimensions=new SizeF(96,96);
        AutoScaleMode=AutoScaleMode.Dpi;
        Font=new Font("Malgun Gothic",10);
        Text="StarWeave   ·   첫 실행";
        ClientSize=new Size(580,376);
        StartPosition=FormStartPosition.CenterScreen;
        Icon=Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
        FormBorderStyle=FormBorderStyle.FixedDialog;
        MaximizeBox=false;
        BackColor=Ink;
        var mark=new PictureBox {Image=Icon.ToBitmap(),Location=new Point(29,26),
            SizeMode=PictureBoxSizeMode.Zoom,Size=new Size(32,32)};
        Controls.Add(mark);
        TextAt("StarWeave",70,24,235,41,17,Color.White,true);
        TextAt("0.14.1   /   WINDOWS  x64",302,34,249,25,9,Mint,true).TextAlign=ContentAlignment.TopRight;
        TextAt("사진 편집에 필요한 파일을 준비합니다",27,86,530,39,15,Color.White,true);
        TextAt("처음 한 번 Python.org, PyPI, GitHub에서 약 252 MiB를 받습니다.\n"+
               "파일과 편집 기능을 확인합니다. 사진은 전송하지 않습니다.\n"+
               "설치 드라이브에 1.1 GB 이상의 여유 공간이 필요합니다.",
               29,138,530,89,10,Color.FromArgb(194,209,229));
        state=TextAt("준비됨",29,237,350,28,10,Mint);
        count=TextAt("0 / 252 MiB",385,237,166,28,10,Color.White);
        count.TextAlign=ContentAlignment.TopRight;
        bar=new ProgressBar {Minimum=0,Maximum=1000,Value=0,
            Location=new Point(31,271),Size=new Size(518,11),Style=ProgressBarStyle.Continuous};
        Controls.Add(bar);
        var notice=ActionAt("라이선스 · 개인정보",30,160,false);
        notice.Click+=delegate {
            using(var f=new Form {Text="StarWeave   ·   외부 소프트웨어와 개인정보",ClientSize=new Size(700,510),
                StartPosition=FormStartPosition.CenterParent,Icon=Icon}) {
                f.Controls.Add(new TextBox {Multiline=true,ScrollBars=ScrollBars.Vertical,ReadOnly=true,
                    BorderStyle=BorderStyle.FixedSingle, Dock=DockStyle.Fill,Font=Font,
                    Text=File.ReadAllText(Path.Combine(Launcher.Root,"NOTICE.md")).Replace("\r\n","\n").Replace("\n","\r\n")});
                f.ShowDialog(this);
            }
        };
        stop=ActionAt("취소",286,88,false);
        start=ActionAt("다운로드 및 실행",384,166,true);
        start.Click+=Begin;
        AcceptButton=start;
        CancelButton=stop;
        stop.Click+=delegate {Close();};
        FormClosing+=delegate(object sender,FormClosingEventArgs e) {
            if(token!=null) {e.Cancel=true;token.Cancel();stop.Enabled=false;state.Text="취소 중입니다…";}
        };
        ResumeLayout(true);
    }
    async void Begin(object sender,EventArgs args) {
        start.Enabled=false;
        state.Text="연결 중…";
        token=new CancellationTokenSource();
        try {
            await Task.Run(()=>Launcher.Prepare(delegate(string name,long done) {
                BeginInvoke((Action)delegate {
                    if(token==null || token.IsCancellationRequested) return;
                    bar.Value=(int)(done*1000/Launcher.Total);
                    state.Text=name;
                    count.Text=(done/1048576.0).ToString("0.0")+" / "+(Launcher.Total/1048576.0).ToString("0.0")+" MiB";
                });
            },token.Token));
            token.Dispose(); token=null;
            DialogResult=DialogResult.OK;
        } catch(OperationCanceledException) {
            token.Dispose(); token=null; DialogResult=DialogResult.Cancel;
        } catch(Exception ex) {
            token.Dispose();token=null;
            state.Text="준비를 마치지 못했습니다.";
            start.Text="다시 시도";
            stop.Enabled=start.Enabled=true;
            MessageBox.Show(this,ex.Message+"\n\n인터넷 연결과 디스크 공간을 확인한 뒤 다시 시도하세요.",
                "StarWeave",MessageBoxButtons.OK,MessageBoxIcon.Warning);
        }
    }
}
