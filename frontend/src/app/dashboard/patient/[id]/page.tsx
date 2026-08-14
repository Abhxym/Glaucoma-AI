"use client";

import { useState, useEffect, useRef } from "react";
import { useParams, useRouter } from "next/navigation";
import { db } from "@/lib/firebase";
import { doc, getDoc, collection, addDoc, query, where, orderBy, getDocs, serverTimestamp } from "firebase/firestore";
import { useAuth } from "@/context/AuthContext";
import { ArrowLeft, Upload, Activity, FileText, Send, ShieldCheck, BrainCircuit, ArrowRight, Database } from "lucide-react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import axios from "axios";

export default function PatientPage() {
  const { id } = useParams();
  const router = useRouter();
  const { user } = useAuth();
  
  const [patient, setPatient] = useState<any>(null);
  const [scans, setScans] = useState<any[]>([]);
  const [activeTab, setActiveTab] = useState("scan");
  
  // Scan State
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [previousScan, setPreviousScan] = useState<any>(null);
  const [autoExplanation, setAutoExplanation] = useState<string | null>(null);
  
  // RAG State
  const [chat, setChat] = useState<{role: string, content: string}[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (user && id) {
      fetchPatient();
      fetchScans();
    }
  }, [user, id]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chat]);

  const fetchPatient = async () => {
    const d = await getDoc(doc(db, "patients", id as string));
    if (d.exists()) setPatient({ id: d.id, ...d.data() });
  };

  const fetchScans = async () => {
    // Avoid composite index requirement by sorting client-side
    const q = query(collection(db, "scans"), where("patient_id", "==", id));
    const snap = await getDocs(q);
    const docs = snap.docs.map(doc => ({ id: doc.id, ...doc.data() }));
    docs.sort((a: any, b: any) => new Date(a.date).getTime() - new Date(b.date).getTime());
    setScans(docs);
  };

  const handleFileChange = (e: any) => {
    if (e.target.files && e.target.files[0]) {
      const f = e.target.files[0];
      setFile(f);
      setPreview(URL.createObjectURL(f));
      setResult(null);
    }
  };

  const handleAnalyze = async () => {
    if (!file || !user) return;
    setAnalyzing(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      
      const res = await axios.post("http://localhost:8000/predict", formData);
      const data = res.data;
      
      if (data.error) throw new Error(data.error);
      
      setResult(data);
      setAutoExplanation(null);
      setExplaining(true);
      if (scans.length > 0) {
        setPreviousScan(scans[scans.length - 1]);
      } else {
        setPreviousScan(null);
      }
      
      // Save to Firebase
      await addDoc(collection(db, "scans"), {
        patient_id: id,
        doctor_uid: user.uid,
        date: new Date().toISOString(),
        vcdr: data.biomarkers.vcdr,
        diagnosis: data.diagnosis,
        probability: data.glaucoma_probability,
        visual_base64: data.visual_base64
      });
      
      fetchScans(); // refresh trends

      // Auto Generate Explanation
      try {
        const ragRes = await axios.post("http://localhost:8000/rag", {
          question: "Please provide a brief, professional clinical explanation of these inferences, analyzing the VCDR, cup area, disc area, ISNT rule compliance, and raw CNN probability.",
          prediction_dict: data
        });
        
        const explanationText = ragRes.data.answer || ragRes.data.error;
        const parametersSummary = `Current Scan Parameters:
• VCDR: ${data.biomarkers.vcdr.toFixed(4)}
• Cup Area: ${data.biomarkers.cup_area} px
• Disc Area: ${data.biomarkers.disc_area} px
• ISNT Rule: ${data.biomarkers.isnt_compliance ? "Followed" : "Broken"}
• CNN Probability: ${(data.cnn_raw_probability * 100).toFixed(1)}%

Clinical Analysis:
${explanationText}`;

        setAutoExplanation(parametersSummary);
      } catch (err) {
        setAutoExplanation("Failed to generate clinical explanation.");
      } finally {
        setExplaining(false);
      }
      
    } catch (err: any) {
      console.error(err);
      alert(err.message || "Failed to analyze");
    } finally {
      setAnalyzing(false);
    }
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || !result) return;
    
    const q = question;
    setChat(prev => [...prev, { role: "user", content: q }]);
    setQuestion("");
    setAsking(true);
    
    try {
      const res = await axios.post("http://localhost:8000/rag", {
        question: q,
        prediction_dict: result
      });
      
      setChat(prev => [...prev, { role: "assistant", content: res.data.answer || res.data.error }]);
    } catch (err) {
      setChat(prev => [...prev, { role: "assistant", content: "Error connecting to RAG service." }]);
    } finally {
      setAsking(false);
    }
  };

  if (!patient) return <div className="text-gray-400">Loading patient profile...</div>;

  const chartData = scans.map((s, i) => ({
    name: `Visit ${i+1} (${new Date(s.date).toLocaleDateString()})`,
    vcdr: s.vcdr
  }));

  return (
    <div className="space-y-6 max-w-5xl mx-auto print:max-w-none print:m-0 print:p-0">
      <div className="flex items-center justify-between pb-6 border-b border-black/10 print-hidden">
        <button onClick={() => router.push("/dashboard")} className="text-black/50 hover:text-black flex items-center gap-2 text-sm font-bold uppercase tracking-wider transition-colors">
          <ArrowLeft className="w-4 h-4" /> Back to Patients
        </button>
      </div>

      <div className="bg-white border border-black/10 rounded-2xl p-8 shadow-sm flex justify-between items-center relative overflow-hidden print:border-none print:shadow-none print:p-0 print:mb-8">
        <div className="absolute top-0 right-0 p-6 opacity-5 print-hidden">
          <FileText className="w-32 h-32" />
        </div>
        <div className="relative z-10">
          <h2 className="text-3xl font-extrabold text-[var(--color-text-main)] tracking-tight print:text-black">{patient.name}</h2>
          <div className="flex gap-4 text-xs font-bold text-[var(--color-text-muted)] mt-3 uppercase tracking-widest print:text-black/70">
            <span className="bg-black/5 px-3 py-1.5 rounded-md print:bg-transparent print:p-0">DOB: {patient.dob}</span>
            <span className="bg-black/5 px-3 py-1.5 rounded-md print:bg-transparent print:p-0">Gender: {patient.gender}</span>
          </div>
        </div>
        <div className="relative z-10 hidden md:block">
          <div className="text-right">
            <div className="text-xs font-bold text-black/40 uppercase tracking-widest mb-1 print:text-black">Patient ID</div>
            <div className="font-mono text-black/60 bg-black/5 px-3 py-1 rounded-md print:bg-transparent print:p-0 print:text-black">{patient.id}</div>
            <div className="hidden print:block font-mono text-black/60 mt-2 text-xs">Report Date: {new Date().toLocaleDateString()}</div>
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex gap-2 border-b border-black/10 pb-px print-hidden">
        {[
          { id: "scan", label: "New Scan", icon: <Upload className="w-4 h-4" /> },
          { id: "history", label: "Scan History", icon: <Database className="w-4 h-4" /> },
          { id: "trends", label: "Trend Analysis", icon: <Activity className="w-4 h-4" /> },
          { id: "rag", label: "Clinical Assistant", icon: <FileText className="w-4 h-4" /> },
        ].map(t => (
          <button
            key={t.id}
            onClick={() => setActiveTab(t.id)}
            className={`flex items-center gap-2 px-6 py-3.5 text-sm font-bold uppercase tracking-wider border-b-2 transition-all ${
              activeTab === t.id ? "border-black text-black bg-black/5" : "border-transparent text-black/40 hover:text-black hover:bg-black/5"
            }`}
          >
            {t.icon} {t.label}
          </button>
        ))}
      </div>

      {/* Tab Contents */}
      <div className="mt-6 print:mt-0">
        {activeTab === "scan" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 print:block">
            {/* LEFT HALF */}
            <div className="space-y-6">
              <div className="bg-white border border-black/10 rounded-2xl p-8 shadow-sm print-hidden">
                <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-6">Upload Fundus Image</h3>
                {!preview ? (
                  <label className="flex flex-col items-center justify-center w-full h-64 border-2 border-black/10 border-dashed rounded-xl cursor-pointer hover:bg-black/5 hover:border-black/30 transition-all">
                    <div className="flex flex-col items-center justify-center pt-5 pb-6">
                      <Upload className="w-10 h-10 text-black/20 mb-4" />
                      <p className="mb-2 text-sm text-[var(--color-text-muted)]"><span className="font-bold text-[var(--color-text-main)]">Click to upload</span> or drag and drop</p>
                    </div>
                    <input type="file" className="hidden" accept="image/*" onChange={handleFileChange} />
                  </label>
                ) : (
                  <div className="space-y-6">
                    <img src={preview} alt="Preview" className="w-full h-64 object-cover rounded-xl border border-black/10 shadow-sm" />
                    <div className="flex gap-3">
                      <button onClick={() => { setPreview(null); setFile(null); setResult(null); setAutoExplanation(null); }} className="flex-1 bg-black/5 border border-black/10 text-black py-3 rounded-xl text-sm font-bold uppercase tracking-wider hover:bg-black/10 transition-colors">
                        Clear Image
                      </button>
                      <button onClick={handleAnalyze} disabled={analyzing || explaining} className="flex-[2] bg-black text-white py-3 rounded-xl text-sm font-bold uppercase tracking-wider hover:bg-neutral-800 transition-colors disabled:opacity-50 flex items-center justify-center gap-2 shadow-md hover:shadow-lg hover:-translate-y-0.5">
                        {analyzing ? <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div> : "Run Neural Analysis"}
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {result && (
                <div className="bg-white border border-black/10 rounded-2xl p-8 flex flex-col shadow-sm print:border-none print:shadow-none print:p-0">
                  <div className="flex justify-between items-center mb-6">
                    <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest print:text-black">Neural Segmentation Output</h3>
                    <button onClick={() => window.print()} className="print-hidden text-xs font-bold bg-black/5 hover:bg-black/10 text-black px-4 py-2 rounded-lg transition-colors flex items-center gap-2">
                      <FileText className="w-3 h-3" /> Print Clinical Report
                    </button>
                  </div>
                  
                  <div className="flex-1 overflow-hidden rounded-xl border border-black/10 mb-6 bg-black/5 flex items-center justify-center relative shadow-inner print-break-inside-avoid print:bg-white print:border-none">
                    <img src={result.visual_base64} alt="Visualization" className="max-h-64 object-contain mix-blend-multiply print:mix-blend-normal" />
                  </div>
                  
                  <div className={`grid ${previousScan ? 'grid-cols-2 md:grid-cols-4' : 'grid-cols-2'} gap-4 mb-4 print-break-inside-avoid`}>
                    {/* Current Scan */}
                    <div className="bg-white border border-black/10 p-5 rounded-xl shadow-sm relative overflow-hidden print:border-black/30 print:shadow-none">
                      <div className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1 relative z-10 print:text-black">New VCDR</div>
                      <div className="text-3xl font-extrabold text-[var(--color-text-main)] tracking-tight relative z-10 print:text-black">{result.biomarkers.vcdr.toFixed(4)}</div>
                    </div>
                    <div className={`p-5 rounded-xl border shadow-sm relative overflow-hidden print:shadow-none print:border-black/30 ${result.diagnosis === 'Glaucoma' ? 'bg-red-50 border-red-200 print:bg-white' : 'bg-green-50 border-green-200 print:bg-white'}`}>
                      <div className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1 relative z-10 print:text-black">New Diagnosis</div>
                      <div className={`text-3xl font-extrabold tracking-tight relative z-10 print:text-black ${result.diagnosis === 'Glaucoma' ? 'text-red-600' : 'text-green-600'}`}>{result.diagnosis}</div>
                    </div>

                    {/* Previous Scan Comparison */}
                    {previousScan && (
                      <>
                        <div className="bg-black/5 border border-transparent p-5 rounded-xl relative overflow-hidden opacity-70 print:bg-white print:border-black/20 print:opacity-100">
                          <div className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1 relative z-10 print:text-black/60">Prev VCDR ({new Date(previousScan.date).toLocaleDateString()})</div>
                          <div className="text-3xl font-extrabold text-[var(--color-text-muted)] tracking-tight relative z-10 print:text-black/60">{previousScan.vcdr.toFixed(4)}</div>
                          <div className="text-[10px] font-bold uppercase tracking-widest mt-2 relative z-10">
                            {result.biomarkers.vcdr > previousScan.vcdr ? (
                              <span className="text-red-500">↑ +{(result.biomarkers.vcdr - previousScan.vcdr).toFixed(4)}</span>
                            ) : result.biomarkers.vcdr < previousScan.vcdr ? (
                              <span className="text-green-500">↓ -{(previousScan.vcdr - result.biomarkers.vcdr).toFixed(4)}</span>
                            ) : (
                              <span className="text-gray-500">No Change</span>
                            )}
                          </div>
                        </div>
                        <div className="bg-black/5 border border-transparent p-5 rounded-xl relative overflow-hidden opacity-70 print:bg-white print:border-black/20 print:opacity-100">
                          <div className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1 relative z-10 print:text-black/60">Prev Diagnosis</div>
                          <div className="text-3xl font-extrabold text-[var(--color-text-muted)] tracking-tight relative z-10 print:text-black/60">{previousScan.diagnosis}</div>
                        </div>
                      </>
                    )}
                  </div>
                  <div className="grid grid-cols-4 gap-3">
                    <div className="bg-black/5 p-3 rounded-lg border border-black/5 text-center">
                      <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1">Cup Area</div>
                      <div className="text-sm font-bold text-[var(--color-text-main)]">{result.biomarkers.cup_area} px</div>
                    </div>
                    <div className="bg-black/5 p-3 rounded-lg border border-black/5 text-center">
                      <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1">Disc Area</div>
                      <div className="text-sm font-bold text-[var(--color-text-main)]">{result.biomarkers.disc_area} px</div>
                    </div>
                    <div className="bg-black/5 p-3 rounded-lg border border-black/5 text-center">
                      <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1">ISNT Rule</div>
                      <div className={`text-sm font-bold ${result.biomarkers.isnt_compliance ? "text-green-600" : "text-red-600"}`}>{result.biomarkers.isnt_compliance ? "Followed" : "Broken"}</div>
                    </div>
                    <div className="bg-black/5 p-3 rounded-lg border border-black/5 text-center">
                      <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-1">CNN Prob</div>
                      <div className="text-sm font-bold text-[var(--color-text-main)]">{(result.cnn_raw_probability * 100).toFixed(1)}%</div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* RIGHT HALF */}
            {result && (
              <div className="bg-white border border-black/10 rounded-2xl p-8 shadow-sm flex flex-col print:border-none print:shadow-none print:p-0 print:break-before-page">
                <h3 className="text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-widest mb-6 flex items-center gap-2 print:text-black">
                  <BrainCircuit className="w-4 h-4 text-purple-600 print:text-black" /> AI Clinical Explanation
                </h3>
                {explaining ? (
                  <div className="flex items-center gap-3 text-sm text-[var(--color-text-muted)] font-medium bg-black/5 p-4 rounded-xl border border-black/5 print-hidden flex-1 justify-center">
                    <div className="w-4 h-4 border-2 border-[var(--color-text-muted)] border-t-transparent rounded-full animate-spin"></div>
                    Generating explainable insights...
                  </div>
                ) : autoExplanation ? (
                  <div className="text-sm leading-relaxed text-[var(--color-text-main)] bg-purple-50/50 p-6 rounded-xl border border-purple-100/50 shadow-sm whitespace-pre-wrap print:bg-white print:border-black/30 print:shadow-none print:text-black flex-1 overflow-auto max-h-[800px]">
                    {autoExplanation}
                  </div>
                ) : (
                  <div className="flex-1 flex items-center justify-center text-sm text-black/40 font-medium bg-black/5 rounded-xl border border-black/5 border-dashed">
                    Explanation unavailable.
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {activeTab === "history" && (
          <div className="bg-white border border-black/10 rounded-2xl p-8 shadow-sm">
            <h3 className="text-xs font-bold text-black/50 uppercase tracking-widest mb-8">Past Scan Records</h3>
            {scans.length === 0 ? (
              <div className="py-16 text-center text-[var(--color-text-muted)] border border-black/10 border-dashed rounded-xl bg-black/5">
                <Database className="w-10 h-10 mx-auto text-black/20 mb-4" />
                <p className="font-medium">No past scans found for this patient.</p>
              </div>
            ) : (
              <div className="space-y-4">
                {scans.map((scan, i) => (
                  <div key={i} className="flex items-center justify-between p-5 rounded-xl border border-black/10 bg-black/5 hover:bg-black/10 transition-colors">
                    <div className="flex items-center gap-6">
                      {scan.visual_base64 ? (
                        <img src={scan.visual_base64} alt="Scan Thumb" className="w-16 h-16 object-cover rounded-lg mix-blend-multiply border border-black/10 shadow-sm" />
                      ) : (
                        <div className="w-16 h-16 bg-white rounded-lg border border-black/10 flex items-center justify-center shadow-sm">
                          <Activity className="w-6 h-6 text-black/20" />
                        </div>
                      )}
                      <div>
                        <div className="text-xs font-bold text-black/40 uppercase tracking-widest mb-1">{new Date(scan.date).toLocaleString()}</div>
                        <div className="text-xl font-extrabold text-[var(--color-text-main)] tracking-tight">VCDR: {scan.vcdr.toFixed(4)}</div>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-xs font-bold text-black/40 uppercase tracking-widest mb-1">Diagnosis</div>
                      <div className={`text-lg font-bold ${scan.diagnosis === 'Glaucoma' ? 'text-red-600' : 'text-green-600'}`}>
                        {scan.diagnosis}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeTab === "trends" && (
          <div className="bg-white border border-black/10 rounded-2xl p-8 shadow-sm">
            <h3 className="text-xs font-bold text-black/50 uppercase tracking-widest mb-8">Longitudinal VCDR Tracking</h3>
            {scans.length < 2 ? (
              <div className="py-16 text-center text-[var(--color-text-muted)] border border-black/10 border-dashed rounded-xl bg-black/5">
                <Activity className="w-10 h-10 mx-auto text-black/20 mb-4" />
                <p className="font-medium">Not enough data. Perform at least 2 scans to view trend analysis.</p>
              </div>
            ) : (
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" vertical={false} />
                    <XAxis dataKey="name" stroke="var(--color-text-muted)" fontSize={12} tickMargin={10} />
                    <YAxis stroke="var(--color-text-muted)" fontSize={12} domain={[0, 1]} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--color-surface)', borderColor: 'var(--color-border)', color: 'var(--color-text-main)' }} />
                    <Line type="monotone" dataKey="vcdr" stroke="#000000" strokeWidth={3} dot={{ r: 6, fill: '#000000', strokeWidth: 0 }} activeDot={{ r: 8 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}

        {activeTab === "rag" && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 h-[650px]">
            {/* Sidebar for Example Questions */}
            <div className="md:col-span-1 bg-white border border-black/10 rounded-2xl p-6 flex flex-col shadow-sm">
              <h3 className="text-xs font-bold text-black/50 uppercase tracking-widest mb-6">Example Inquiries</h3>
              <div className="flex-1 overflow-y-auto space-y-3 pr-2 custom-scrollbar">
                {[
                  "What does this VCDR value indicate?",
                  "Why is this patient classified as Glaucoma?",
                  "What treatment options are available?",
                  "Explain the ISNT rule violation.",
                  "Is this early or advanced glaucoma?"
                ].map((q, i) => (
                  <button
                    key={i}
                    onClick={() => setQuestion(q)}
                    className="w-full text-left px-4 py-3 rounded-xl bg-black/5 hover:bg-black/10 border border-transparent hover:border-black/20 text-sm font-medium text-[var(--color-text-main)] transition-all flex items-center justify-between group"
                  >
                    <span>{q}</span>
                    <ArrowRight className="w-3 h-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                  </button>
                ))}
              </div>
            </div>

            {/* Chatbot Area */}
            <div className="md:col-span-2 bg-white border border-black/10 rounded-2xl flex flex-col overflow-hidden shadow-sm">
              <div className="bg-black border-b border-black/10 p-6 flex items-center gap-4">
                <div className="bg-white/10 p-2 rounded-lg">
                  <BrainCircuit className="w-6 h-6 text-white" />
                </div>
                <div>
                  <h3 className="text-sm font-extrabold text-white uppercase tracking-widest">Clinical AI Assistant</h3>
                  <p className="text-xs text-white/60 mt-1 font-medium">Contextualized to {patient.name}'s latest scan results.</p>
                </div>
              </div>
              
              <div className="flex-1 overflow-y-auto p-4 space-y-4">
                {!result && chat.length === 0 && (
                  <div className="text-center text-[var(--color-text-muted)] mt-20">
                    <FileText className="w-12 h-12 mx-auto mb-4 opacity-50" />
                    <p>Please run a scan in the "New Scan" tab first to provide context for the assistant.</p>
                  </div>
                )}
                {chat.map((m, i) => (
                  <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                    <div className={`max-w-[80%] rounded-2xl px-5 py-3 ${m.role === 'user' ? 'bg-black text-white' : 'bg-gray-100 text-[var(--color-text-main)] border border-[var(--color-border)]'}`}>
                      <div className={`text-xs mb-1 ${m.role === 'user' ? 'text-white/70' : 'text-[var(--color-text-muted)]'}`}>{m.role === 'user' ? 'You' : 'Gemini'}</div>
                      <div className="whitespace-pre-wrap text-sm leading-relaxed">{m.content}</div>
                    </div>
                  </div>
                ))}
                {asking && (
                  <div className="flex justify-start">
                    <div className="bg-gray-100 border border-[var(--color-border)] rounded-2xl px-5 py-3">
                      <div className="flex space-x-1.5">
                        <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                        <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                        <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                      </div>
                    </div>
                  </div>
                )}
                <div ref={chatEndRef} />
              </div>

              <div className="p-6 border-t border-black/10 bg-white">
                <form onSubmit={handleAsk} className="flex gap-3">
                  <input
                    type="text"
                    value={question}
                    onChange={e => setQuestion(e.target.value)}
                    placeholder="Ask about this patient's diagnosis or VCDR..."
                    disabled={!result || asking}
                    className="flex-1 bg-black/5 border border-transparent rounded-xl px-5 py-4 text-sm text-black font-medium focus:outline-none focus:bg-white focus:border-black transition-all disabled:opacity-50"
                  />
                  <button type="submit" disabled={!result || asking || !question.trim()} className="bg-black text-white px-6 py-4 rounded-xl hover:bg-neutral-800 disabled:opacity-50 transition-all flex items-center justify-center shadow-md hover:shadow-lg hover:-translate-y-0.5">
                    <Send className="w-5 h-5" />
                  </button>
                </form>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
