"use client";

import { useState } from "react";
import { signInWithEmailAndPassword, createUserWithEmailAndPassword } from "firebase/auth";
import { auth, db } from "@/lib/firebase";
import { doc, setDoc, serverTimestamp } from "firebase/firestore";
import { useRouter } from "next/navigation";
import { Activity, ArrowRight, Shield, Clock, Users, Zap, Bell, X, Settings, Database, Lock, Eye, LayoutDashboard, BrainCircuit, ShieldCheck, Stethoscope } from "lucide-react";

export default function LandingPage() {
  const [isLogin, setIsLogin] = useState(true);
  const [role, setRole] = useState<"doctor" | "admin">("doctor");
  
  // Form State
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [medicalId, setMedicalId] = useState("");
  const [hospitalName, setHospitalName] = useState("");
  const [accessCode, setAccessCode] = useState("");
  
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const router = useRouter();

  const handleAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      if (isLogin) {
        await signInWithEmailAndPassword(auth, email, password);
        router.push("/dashboard");
      } else {
        // Registration Validations
        if (role === "doctor") {
          const medIdRegex = /^MED-\d{4,6}$/;
          if (!medIdRegex.test(medicalId)) {
            throw new Error("Invalid Medical ID format. Expected format: MED-XXXXX");
          }
          if (!name.trim() || !hospitalName.trim()) {
            throw new Error("Name and Hospital affiliation are required.");
          }
        } else if (role === "admin") {
          if (accessCode !== "ADMIN-SECRET-2026") {
            throw new Error("Invalid Admin Access Code.");
          }
          if (!name.trim()) {
            throw new Error("Name is required.");
          }
        }

        const userCredential = await createUserWithEmailAndPassword(auth, email, password);
        const user = userCredential.user;

        // Save Profile to Firestore
        const profileData: any = {
          uid: user.uid,
          email: user.email,
          role: role,
          name: name.trim(),
          createdAt: serverTimestamp(),
        };

        if (role === "doctor") {
          profileData.medicalId = medicalId.trim();
          profileData.hospitalName = hospitalName.trim();
        }

        await setDoc(doc(db, "users", user.uid), profileData);
        router.push("/dashboard");
      }
    } catch (err: any) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--color-background)] text-[var(--color-text-main)] font-sans overflow-x-hidden selection:bg-black selection:text-white">
      {/* Navbar */}
      <nav className="flex justify-between items-center px-8 py-6 max-w-7xl mx-auto sticky top-0 z-40 bg-[var(--color-background)]/80 backdrop-blur-md border-b border-black/5">
        <div className="flex items-center gap-2">
          <div className="bg-[#1a1c24] text-white p-1.5 rounded-lg">
            <Activity className="w-5 h-5" />
          </div>
          <span className="text-xl font-bold tracking-tight text-[#1a1c24]">GlaucomaAI</span>
        </div>
        <div className="flex items-center gap-4">
          <button 
            onClick={() => { setIsLogin(true); setShowAuthModal(true); }}
            className="text-sm font-semibold px-4 py-2 hover:bg-black/5 rounded-lg transition-colors border border-transparent"
          >
            Sign In
          </button>
          <button 
            onClick={() => { setIsLogin(false); setShowAuthModal(true); }}
            className="text-sm font-semibold bg-[#1a1c24] text-white px-5 py-2 rounded-lg hover:bg-black transition-colors shadow-lg hover:shadow-xl hover:-translate-y-0.5"
          >
            Get Started
          </button>
        </div>
      </nav>

      {/* Hero Section */}
      <section className="max-w-7xl mx-auto px-8 pt-20 pb-32 grid grid-cols-1 lg:grid-cols-2 gap-16 items-center">
        {/* Left Column - Content */}
        <div className="space-y-8 relative z-10">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-black/10 bg-black/5 text-xs font-semibold text-[var(--color-text-muted)] tracking-widest uppercase">
            <Activity className="w-3.5 h-3.5" />
            AI-Powered Clinical Decision Support
          </div>
          
          <h1 className="text-6xl md:text-7xl font-extrabold leading-[1.1] tracking-tight text-[var(--color-text-main)]">
            Healthcare AI that <br/>
            <span className="text-black/40">Thinks with You</span>
          </h1>
          
          <p className="text-lg text-[var(--color-text-muted)] max-w-lg leading-relaxed font-medium">
            GlaucomaAI analyses fundus images, predicts VCDR biomarkers, and auto-generates personalised clinical insights. Your intelligent partner at the bedside.
          </p>
          
          <div className="flex items-center gap-4 pt-4">
            <button 
              onClick={() => { setIsLogin(false); setShowAuthModal(true); }}
              className="bg-[#1a1c24] text-white px-6 py-3.5 rounded-xl font-semibold flex items-center gap-2 hover:bg-black transition-all hover:gap-3 shadow-xl hover:shadow-2xl hover:-translate-y-1"
            >
              Enter Dashboard <ArrowRight className="w-4 h-4" />
            </button>
            <button 
              onClick={() => { setIsLogin(false); setShowAuthModal(true); }}
              className="px-6 py-3.5 rounded-xl font-semibold border border-black/10 hover:border-black/30 hover:bg-black/5 transition-all text-[var(--color-text-main)]"
            >
              Create Account
            </button>
          </div>

          <div className="grid grid-cols-4 gap-4 pt-12 border-t border-black/10 mt-12">
            <div>
              <div className="text-2xl font-extrabold flex items-center gap-1 text-[var(--color-text-main)]">&lt; 1s</div>
              <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mt-1">Risk Analysis</div>
            </div>
            <div>
              <div className="text-2xl font-extrabold text-[var(--color-text-main)]">4 Roles</div>
              <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mt-1">Access Levels</div>
            </div>
            <div>
              <div className="text-2xl font-extrabold text-[var(--color-text-main)]">100%</div>
              <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mt-1">Data Private</div>
            </div>
            <div>
              <div className="text-2xl font-extrabold text-[var(--color-text-main)]">24/7</div>
              <div className="text-[10px] font-bold text-[var(--color-text-muted)] uppercase tracking-widest mt-1">Monitoring</div>
            </div>
          </div>
        </div>

        {/* Right Column - Abstract UI Mockup */}
        <div className="relative h-[500px] w-full lg:w-[120%] lg:-ml-12 perspective-1000 z-0">
          <div className="absolute inset-0 bg-[#e8e8e8] border border-black/10 rounded-2xl shadow-2xl overflow-hidden transform rotate-y-[-5deg] rotate-x-[2deg] translate-x-12 transition-transform duration-700 hover:rotate-y-[0deg] hover:rotate-x-[0deg]">
            <div className="h-8 border-b border-black/5 flex items-center px-4 gap-1.5">
              <div className="w-2.5 h-2.5 rounded-full bg-black/20"></div>
              <div className="w-2.5 h-2.5 rounded-full bg-black/20"></div>
              <div className="w-2.5 h-2.5 rounded-full bg-black/20"></div>
              <span className="ml-4 text-xs font-semibold text-black/40">GlaucomaAI — Clinical Dashboard</span>
            </div>
            <div className="p-6">
              <div className="flex gap-4 mb-6">
                <div className="w-16 h-3 bg-black/80 rounded-full"></div>
                <div className="w-24 h-10 bg-black/80 rounded-lg -mt-3"></div>
                <div className="w-32 h-10 bg-black/5 rounded-lg -mt-3"></div>
              </div>
              <div className="h-64 bg-black/5 rounded-xl border border-black/5 relative overflow-hidden">
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/50 to-transparent -translate-x-full animate-[shimmer_2s_infinite]"></div>
              </div>
              <div className="flex gap-4 mt-4">
                <div className="h-12 flex-1 bg-black/5 rounded-xl border border-black/5"></div>
                <div className="h-12 flex-1 bg-black/5 rounded-xl border border-black/5"></div>
              </div>
            </div>
          </div>

          <div className="absolute top-1/2 left-0 -translate-y-1/2 -translate-x-12 z-20 w-96 bg-[#1a1c24] text-white p-5 rounded-xl shadow-2xl border border-white/10 hover:scale-105 transition-transform duration-300">
            <h3 className="font-semibold text-sm mb-1">RAG Context Established</h3>
            <p className="text-xs text-white/60">The AI assistant has ingested the patient's latest fundus biomarkers.</p>
          </div>

          <div className="absolute bottom-12 left-12 z-30 bg-[#1a1c24] text-white p-4 rounded-xl shadow-2xl border border-white/10 flex items-start gap-3 w-64 hover:scale-105 transition-transform duration-300 animate-pulse">
            <div className="w-2 h-2 rounded-full bg-red-400 mt-1.5 shadow-[0_0_8px_rgba(248,113,113,0.8)]"></div>
            <div>
              <h3 className="font-semibold text-sm">Critical Alert</h3>
              <p className="text-xs text-white/50 mt-0.5">VCDR &gt; 0.8 — High Glaucoma Risk</p>
            </div>
          </div>
        </div>
      </section>

      {/* Features Grid Section */}
      <section className="bg-white py-24 border-y border-black/5">
        <div className="max-w-7xl mx-auto px-8">
          <div className="text-center mb-16">
            <h2 className="text-4xl font-extrabold text-[#1a1c24] mb-4">Enterprise-Grade Clinical Intelligence</h2>
            <p className="text-lg text-[var(--color-text-muted)] max-w-2xl mx-auto">A unified platform integrating state-of-the-art computer vision models with advanced retrieval-augmented generation (RAG).</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {[
              { icon: <Eye />, title: "Fundus Analysis", desc: "Automated segmentation of the optic disc and cup using advanced Transformer architectures." },
              { icon: <Activity />, title: "VCDR Calculation", desc: "Pixel-perfect measurement of the Vertical Cup-to-Disc ratio for objective diagnosis." },
              { icon: <BrainCircuit />, title: "RAG Assistant", desc: "Chat directly with a clinical AI contextualised to your patient's exact scan parameters." },
              { icon: <Lock />, title: "Secure Storage", desc: "HIPAA-compliant data architecture powered by Google Firebase and local processing." }
            ].map((feat, i) => (
              <div key={i} className="bg-gray-50 border border-gray-100 rounded-2xl p-6 hover:shadow-xl hover:-translate-y-1 transition-all duration-300 group">
                <div className="w-12 h-12 bg-white rounded-xl shadow-sm flex items-center justify-center text-[#1a1c24] mb-6 group-hover:scale-110 transition-transform">
                  {feat.icon}
                </div>
                <h3 className="text-xl font-bold text-[#1a1c24] mb-2">{feat.title}</h3>
                <p className="text-[var(--color-text-muted)] text-sm leading-relaxed">{feat.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Pipeline Animation Section */}
      <section className="py-24 bg-[#1a1c24] text-white relative overflow-hidden">
        {/* Background ambient glow */}
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-blue-500/20 blur-[120px] rounded-full pointer-events-none"></div>
        
        <div className="max-w-7xl mx-auto px-8 relative z-10">
          <div className="text-center mb-16">
            <h2 className="text-4xl font-extrabold mb-4">The Prediction Pipeline</h2>
            <p className="text-lg text-white/50 max-w-2xl mx-auto">How raw fundus imagery becomes actionable clinical intelligence in milliseconds.</p>
          </div>

          <div className="flex flex-col lg:flex-row items-center justify-between gap-4">
            {/* Step 1 */}
            <div className="flex-1 bg-[#23263a] border border-white/10 rounded-2xl p-6 relative w-full text-center hover:border-blue-500/50 transition-colors">
              <div className="w-16 h-16 mx-auto bg-black/30 rounded-full flex items-center justify-center mb-4 border border-white/5">
                <LayoutDashboard className="w-8 h-8 text-blue-400" />
              </div>
              <h3 className="font-bold text-lg mb-2">1. Image Upload</h3>
              <p className="text-sm text-white/50">High-resolution retinal fundus images are uploaded via the secure CDSS portal.</p>
            </div>

            <ArrowRight className="w-8 h-8 text-white/20 hidden lg:block flex-shrink-0 animate-pulse" />

            {/* Step 2 */}
            <div className="flex-1 bg-[#23263a] border border-white/10 rounded-2xl p-6 relative w-full text-center hover:border-blue-500/50 transition-colors">
              <div className="w-16 h-16 mx-auto bg-black/30 rounded-full flex items-center justify-center mb-4 border border-white/5 relative">
                <div className="absolute inset-0 border-2 border-blue-500/30 rounded-full animate-[spin_3s_linear_infinite]"></div>
                <BrainCircuit className="w-8 h-8 text-purple-400" />
              </div>
              <h3 className="font-bold text-lg mb-2">2. Neural Processing</h3>
              <p className="text-sm text-white/50">YOLOv8 isolates the optic disc, while the Transformer Segmenter precisely maps the cup.</p>
            </div>

            <ArrowRight className="w-8 h-8 text-white/20 hidden lg:block flex-shrink-0 animate-pulse" style={{ animationDelay: '500ms' }} />

            {/* Step 3 */}
            <div className="flex-1 bg-[#23263a] border border-white/10 rounded-2xl p-6 relative w-full text-center hover:border-blue-500/50 transition-colors">
              <div className="w-16 h-16 mx-auto bg-black/30 rounded-full flex items-center justify-center mb-4 border border-white/5">
                <Database className="w-8 h-8 text-green-400" />
              </div>
              <h3 className="font-bold text-lg mb-2">3. RAG Synthesis</h3>
              <p className="text-sm text-white/50">VCDR calculations are injected into the Gemini context window alongside clinical guidelines.</p>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-black/10 py-12 text-center text-[var(--color-text-muted)] text-sm">
        <p>© 2026 GlaucomaAI Clinical Systems. All rights reserved.</p>
      </footer>

      {/* Light Theme Auth Modal */}
      {showAuthModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4 opacity-100 animate-[fadeIn_0.2s_ease-out]">
          <div className="bg-[var(--color-surface)] border border-[var(--color-border)] rounded-2xl shadow-2xl p-8 w-full max-w-md relative transform transition-all max-h-[90vh] overflow-y-auto">
            <button 
              onClick={() => setShowAuthModal(false)}
              className="absolute top-4 right-4 text-[var(--color-text-muted)] hover:text-black transition-colors bg-black/5 hover:bg-black/10 rounded-full p-1"
            >
              <X className="w-5 h-5" />
            </button>
            
            <div className="flex items-center justify-center gap-2 mb-6">
              <div className="bg-[#1a1c24] text-white p-1.5 rounded-lg shadow-md">
                <Activity className="w-6 h-6" />
              </div>
              <span className="text-2xl font-extrabold text-[var(--color-text-main)] tracking-tight">GlaucomaAI</span>
            </div>

            <h2 className="text-xl font-bold text-center text-[var(--color-text-main)] mb-6">
              {isLogin ? "Welcome Back" : "Create an Account"}
            </h2>

            {error && (
              <div className="bg-red-50 border border-red-200 text-red-600 text-sm p-3 rounded-lg mb-6 flex items-start gap-2">
                <Activity className="w-4 h-4 mt-0.5 flex-shrink-0" />
                <span className="font-medium">{error}</span>
              </div>
            )}

            {/* Role Toggle */}
            <div className="flex p-1 bg-black/5 rounded-xl mb-6">
              <button
                type="button"
                onClick={() => setRole("doctor")}
                className={`flex-1 py-2 text-sm font-semibold rounded-lg flex items-center justify-center gap-2 transition-all ${role === "doctor" ? "bg-white text-blue-600 shadow-sm border border-black/5" : "text-gray-500 hover:text-gray-700"}`}
              >
                <Stethoscope className="w-4 h-4" /> Doctor
              </button>
              <button
                type="button"
                onClick={() => setRole("admin")}
                className={`flex-1 py-2 text-sm font-semibold rounded-lg flex items-center justify-center gap-2 transition-all ${role === "admin" ? "bg-white text-purple-600 shadow-sm border border-black/5" : "text-gray-500 hover:text-gray-700"}`}
              >
                <ShieldCheck className="w-4 h-4" /> System Admin
              </button>
            </div>

            <form onSubmit={handleAuth} className="space-y-4">
              {!isLogin && (
                <div>
                  <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1">Full Name</label>
                  <input
                    type="text"
                    required
                    className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all shadow-sm"
                    placeholder={role === "doctor" ? "Dr. Jane Doe" : "Jane Doe"}
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </div>
              )}

              {!isLogin && role === "doctor" && (
                <>
                  <div>
                    <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1">Medical ID <span className="lowercase font-normal normal-case">(Format: MED-XXXXX)</span></label>
                    <input
                      type="text"
                      required
                      className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all shadow-sm uppercase placeholder:normal-case"
                      placeholder="MED-12345"
                      value={medicalId}
                      onChange={(e) => setMedicalId(e.target.value.toUpperCase())}
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1">Hospital Affiliation</label>
                    <input
                      type="text"
                      required
                      className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all shadow-sm"
                      placeholder="City General Hospital"
                      value={hospitalName}
                      onChange={(e) => setHospitalName(e.target.value)}
                    />
                  </div>
                </>
              )}

              {!isLogin && role === "admin" && (
                <div>
                  <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1 flex items-center gap-1"><Lock className="w-3 h-3" /> Admin Access Code</label>
                  <input
                    type="password"
                    required
                    className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-purple-500 focus:ring-2 focus:ring-purple-500/20 transition-all shadow-sm"
                    placeholder="Enter secret access code"
                    value={accessCode}
                    onChange={(e) => setAccessCode(e.target.value)}
                  />
                </div>
              )}

              <div>
                <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1">Email Address</label>
                <input
                  type="email"
                  required
                  className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all shadow-sm"
                  placeholder={role === "doctor" ? "doctor@hospital.com" : "admin@system.com"}
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
              
              <div>
                <label className="block text-xs font-bold text-[var(--color-text-muted)] uppercase tracking-wider mb-1">Password</label>
                <input
                  type="password"
                  required
                  className="w-full bg-white border border-[var(--color-border)] rounded-lg px-4 py-2.5 text-[var(--color-text-main)] focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/20 transition-all shadow-sm"
                  placeholder="••••••••"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </div>

              <button
                type="submit"
                disabled={loading}
                className={`w-full text-white font-bold py-3 rounded-xl transition-all flex items-center justify-center gap-2 mt-6 shadow-md hover:shadow-lg disabled:opacity-50 disabled:hover:shadow-none ${role === "doctor" ? "bg-blue-600 hover:bg-blue-700" : "bg-purple-600 hover:bg-purple-700"}`}
              >
                {loading ? "Authenticating..." : (isLogin ? "Sign In Securely" : `Register as ${role === "doctor" ? "Doctor" : "Admin"}`)}
                {!loading && <ArrowRight className="w-4 h-4" />}
              </button>
            </form>

            <div className="mt-8 text-center pt-6 border-t border-black/5">
              <p className="text-sm text-[var(--color-text-muted)]">
                {isLogin ? "Don't have an account?" : "Already have an account?"}
              </p>
              <button
                onClick={() => {
                  setIsLogin(!isLogin);
                  setError("");
                }}
                className={`mt-2 text-sm font-bold hover:underline transition-colors ${role === "doctor" ? "text-blue-600" : "text-purple-600"}`}
              >
                {isLogin ? "Create an account" : "Sign in instead"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
