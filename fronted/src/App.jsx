import React, { useState, useEffect } from 'react';
import './App.css';
import { LayoutDashboard, Stethoscope, Users, Activity, AlertTriangle, ArrowRight, ShieldCheck, Database } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts';

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [stats, setStats] = useState(null);
  
  // API Baglantisi Statu
  const [apiConnected, setApiConnected] = useState(false);
  
  // Predict Form State
  const [formData, setFormData] = useState({
    time_in_hospital: 3,
    num_medications: 15,
    num_procedures: 1,
    number_diagnoses: 5,
    age: 6,
    insulin: 1,
    diabetesMed: 1,
    change: 0,
    diag_1: "Diyabet",
    race: "Caucasian"
  });
  
  const [predictionResult, setPredictionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  
  // LocalStorage'tan hastalari cek veya bos dizi yap
  const [patientsList, setPatientsList] = useState([]);

  // Mock data for Dashboard Charts
  const barData = [
    { name: '[40-50)', patientCount: 400 },
    { name: '[50-60)', patientCount: 800 },
    { name: '[60-70)', patientCount: 1200 },
    { name: '[70-80)', patientCount: 1800 },
    { name: '[80-90)', patientCount: 1500 },
  ];
  
  const pieData = [
    { name: 'Yüksek Risk (<30)', value: 11.2 },
    { name: 'Düşük Risk', value: 88.8 },
  ];
  const COLORS = ['#ef4444', '#22c55e'];

  useEffect(() => {
    // Sayfa yuklendiginde Backend FastAPI '/stats' ile konusmayi dener
    fetch('http://127.0.0.1:8000/stats')
      .then(res => res.json())
      .then(data => {
        setStats(data);
        setApiConnected(true);
      })
      .catch(err => {
        console.warn("API Bağlantısı Sağlanamadı. Çevrimdışı (Offline) moda geçildi.");
        setApiConnected(false);
        setStats({
          total_patients_analyzed: 101766,
          high_risk_percentage: 11.2,
          top_risk_factors: ["Hastanede Kalış Süresi", "İlaç Sayısı", "İnsülin Değişimi"],
          model_accuracy: "Yok (Bağlantı x)"
        });
      });
  }, []);

  const handlePredictSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    
    // String (text) olarak gelen değerleri FastAPI ve XGBoost için sayısal (int/float) veriye formatlıyoruz
    const payload = {
      ...formData,
      time_in_hospital: parseFloat(formData.time_in_hospital),
      num_medications: parseFloat(formData.num_medications),
      num_procedures: parseFloat(formData.num_procedures),
      number_diagnoses: parseFloat(formData.number_diagnoses),
      age: parseInt(formData.age),
      insulin: parseInt(formData.insulin),
      diabetesMed: parseInt(formData.diabetesMed),
      change: parseInt(formData.change),
    };

    try {
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload)
      });
      
      const data = await response.json();
      setPredictionResult(data);
      
      // Tahmin edilen hastayi anlik hasta takibi tablosuna ekle
      setPatientsList([{ 
        ...payload, 
        risk: data.prediction === 1 ? 'Yüksek' : 'Düşük', 
        prob: data.risk_probability 
      }, ...patientsList]);
      
    } catch (error) {
      console.warn("Bağlantı hatası, yapay zeka devre dışı. Kural tabanlı fallback kod çalışıyor...", error);
      // Fallback Engine (API Bozuksa da Uygulamanin cokmemesi icin)
      let r_score = 0;
      if (payload.time_in_hospital > 5) r_score += 40;
      if (payload.num_medications > 20) r_score += 30;
      if (payload.num_procedures > 3) r_score += 20;
      
      const isHighRisk = r_score > 50;
      
      const fallbackResult = {
        prediction: isHighRisk ? 1 : 0,
        risk_probability: Math.min(r_score, 99) / 100,
        top_factors: [
          { factor: "Kural Tabanlı: Hastanede Kalış Süresi", impact: 0.40 },
          { factor: "Kural Tabanlı: Kesilen İlaç Sayısı", impact: 0.30 }
        ],
        warning: "FastAPI Backend kapalı! Model bağlantısı kurulamadığı için lokal Kural-Motoru (Fallback) çalıştı."
      };
      
      setPredictionResult(fallbackResult);
      setPatientsList([{ 
        ...payload, 
        risk: isHighRisk ? 'Yüksek' : 'Düşük', 
        prob: fallbackResult.risk_probability 
      }, ...patientsList]);
    }
    
    setLoading(false);
  };

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  return (
    <div className="app-container">
      {/* SOL YAN MENÜ (SIDEBAR) */}
      <div className="sidebar">
        <div className="logo-container">
          <Activity size={32} />
          <span>ReadmitAI</span>
        </div>
        
        <div className="nav-links">
          <div className={`nav-item ${activeTab === 'dashboard' ? 'active' : ''}`} onClick={() => setActiveTab('dashboard')}>
            <LayoutDashboard size={20} />
            Klinik Özeti
          </div>
          <div className={`nav-item ${activeTab === 'predict' ? 'active' : ''}`} onClick={() => setActiveTab('predict')}>
            <Stethoscope size={20} />
            Yeni Hasta Tahmini
          </div>
          <div className={`nav-item ${activeTab === 'patients' ? 'active' : ''}`} onClick={() => setActiveTab('patients')}>
            <Users size={20} />
            İncelenen Hastalar
          </div>
        </div>
        
        <div style={{marginTop: 'auto', padding: '1rem', backgroundColor: '#f1f5f9', borderRadius: '12px', fontSize: '0.85rem', color: 'var(--text-light)'}}>
          <Database size={16} style={{marginBottom: '0.5rem', color: apiConnected ? 'var(--success)' : 'var(--danger)'}} />
          <div><strong>Sistem Durumu:</strong> {apiConnected ? 'Çevrimiçi (API Aktif)' : 'Çevrimdışı (API Kapalı)'}</div>
          <div style={{marginTop: '0.25rem'}}>Model: XGBoost (M.L)</div>
        </div>
      </div>

      {/* SAĞ ANA İÇERİK (MAIN CONTENT) */}
      <div className="main-content">
      
        {/* TAB 1: DASHBOARD */}
        {activeTab === 'dashboard' && (
          <div>
            <div className="header">
              <h1>Klinik Durum Gösterge Paneli</h1>
              <p>Toplanılan ve temizlenen {stats?.total_patients_analyzed ? stats.total_patients_analyzed.toLocaleString() : '101,766'} hastanın makine öğrenmesi istatistikleri.</p>
            </div>
            
            <div className="metrics-grid">
              <div className="metric-card">
                <div className="metric-header">
                  <span>Sistem Kayıtlı Hasta</span>
                  <Users size={18} />
                </div>
                <div className="metric-value">{stats?.total_patients_analyzed ? stats.total_patients_analyzed.toLocaleString() : '101,766'}</div>
              </div>
              <div className="metric-card" style={{borderLeft: '4px solid var(--danger)'}}>
                <div className="metric-header">
                  <span>Yeniden Yatış Oranı (Risk)</span>
                  <AlertTriangle size={18} color="var(--danger)" />
                </div>
                <div className="metric-value">% {stats?.high_risk_percentage}</div>
              </div>
              <div className="metric-card" style={{borderLeft: '4px solid var(--success)'}}>
                <div className="metric-header">
                  <span>Model AUC Doğruluğu</span>
                  <ShieldCheck size={18} color="var(--success)" />
                </div>
                <div className="metric-value">{stats?.model_accuracy}</div>
              </div>
            </div>

            <div className="charts-grid">
              <div className="chart-card">
                <h3 style={{marginBottom: '1.5rem', color: 'var(--text-light)', fontSize: '1.1rem'}}>Yaş Gruplarına Göre Klinik Dağılım</h3>
                <div style={{height: 300}}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={barData}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} opacity={0.5} />
                      <XAxis dataKey="name" tick={{fill: '#64748b'}} tickLine={false} axisLine={false} />
                      <YAxis tick={{fill: '#64748b'}} tickLine={false} axisLine={false} />
                      <Tooltip cursor={{fill: 'transparent'}} contentStyle={{borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)'}} />
                      <Bar dataKey="patientCount" fill="var(--primary)" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
              
              <div className="chart-card">
                <h3 style={{marginBottom: '1rem', color: 'var(--text-light)', fontSize: '1.1rem'}}>Yeniden Yatış (Readmission) Profili</h3>
                <div style={{height: 300}}>
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={pieData} innerRadius={70} outerRadius={100} paddingAngle={5} dataKey="value" stroke="none">
                        {pieData.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={{borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)'}} />
                    </PieChart>
                  </ResponsiveContainer>
                  <div style={{display: 'flex', justifyContent: 'center', gap: '2rem', marginTop: '-1rem'}}>
                    <div style={{display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.85rem'}}>
                      <div style={{width: 10, height: 10, borderRadius: '50%', backgroundColor: COLORS[0]}}></div> %{pieData[0].value} Riskli
                    </div>
                    <div style={{display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.85rem'}}>
                      <div style={{width: 10, height: 10, borderRadius: '50%', backgroundColor: COLORS[1]}}></div> %{pieData[1].value} Güvenli
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: TAHMİN (PREDICT) FORMU */}
        {activeTab === 'predict' && (
          <div>
            <div className="header">
              <h1>Klinik Karar Destek AI (CDSS)</h1>
              <p>Hastanın bilgilerini doldurarak XGBoost algoritmamız üzerinden 30-Gün yeniden yatış riskini hesaplayın.</p>
            </div>
            
            <div className="form-container">
              <form onSubmit={handlePredictSubmit}>
                <div className="form-grid">
                  <div className="form-group">
                    <label>Hastanede Kalış Süresi (Gün)</label>
                    <input type="number" name="time_in_hospital" min="1" max="14" value={formData.time_in_hospital} onChange={handleChange} required />
                  </div>
                  <div className="form-group">
                    <label>Kullanılan İlaç Sayısı (Toplam)</label>
                    <input type="number" name="num_medications" min="1" max="80" value={formData.num_medications} onChange={handleChange} required />
                  </div>
                  <div className="form-group">
                    <label>Tıbbi İşlem Sayısı (Procedures)</label>
                    <input type="number" name="num_procedures" min="0" max="10" value={formData.num_procedures} onChange={handleChange} required />
                  </div>
                  <div className="form-group">
                    <label>Kayıtlı Kronik Teşhis Sayısı</label>
                    <input type="number" name="number_diagnoses" min="1" max="16" value={formData.number_diagnoses} onChange={handleChange} required />
                  </div>
                  
                  <div className="form-group">
                    <label>Hastanın Yaş Grubu</label>
                    <select name="age" value={formData.age} onChange={handleChange}>
                      <option value="2">[20-30)</option>
                      <option value="3">[30-40)</option>
                      <option value="4">[40-50)</option>
                      <option value="5">[50-60)</option>
                      <option value="6">[60-70)</option>
                      <option value="7">[70-80)</option>
                      <option value="8">[80-90)</option>
                      <option value="9">[90-100]</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>İnsülin Kullanım Durumu</label>
                    <select name="insulin" value={formData.insulin} onChange={handleChange}>
                      <option value="0">Kullanılmadı (No)</option>
                      <option value="1">Dozu Sabit (Steady)</option>
                      <option value="2">Dozu Arttırıldı (Up)</option>
                      <option value="3">Dozu Azaltıldı (Down)</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>Herhangi Bir Diyabet İlacı mı?</label>
                    <select name="diabetesMed" value={formData.diabetesMed} onChange={handleChange}>
                      <option value="0">Hayır (Sadece Diyet)</option>
                      <option value="1">Evet (İlaçlı Tedavi)</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>İlaç Değişimi Oldu mu?</label>
                    <select name="change" value={formData.change} onChange={handleChange}>
                      <option value="0">Değişim Yok (No)</option>
                      <option value="1">Değişim Yapıldı (Ch)</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>Ana Teşhis Sınıfı (ICD-9 Çıkarımı)</label>
                    <select name="diag_1" value={formData.diag_1} onChange={handleChange}>
                      <option value="Diyabet">Diyabet (Endokrin)</option>
                      <option value="Dolasim">Kalp & Dolaşım Sistemi</option>
                      <option value="Solunum">Solunum Yolları</option>
                      <option value="Sindirim">Sindirim Sistemi</option>
                      <option value="Yaralanma">Travma / Yaralanma</option>
                      <option value="Kas-Iskelet">Kas & İskelet Sistemi</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>Etnik Köken / Irk</label>
                    <select name="race" value={formData.race} onChange={handleChange}>
                      <option value="Caucasian">Kafkas (Caucasian)</option>
                      <option value="AfricanAmerican">Afrikalı Amerikalı</option>
                      <option value="Hispanic">Hispanik</option>
                      <option value="Other">Diğer Tabiyetler</option>
                    </select>
                  </div>
                </div>
                <button type="submit" className="btn-primary" disabled={loading}>
                  {loading ? 'Yapay Zeka Tensörleri Hesaplanıyor...' : <><Activity size={20} /> Makine Öğrenmesi (AI) Tahminini Başlat</>}
                </button>
              </form>
              
              {predictionResult && (
                <div className={`result-card ${predictionResult.prediction === 1 ? 'result-danger' : 'result-success'}`}>
                  {predictionResult.warning && (
                    <div style={{marginBottom: '1.5rem', padding: '1rem', backgroundColor: 'rgba(255, 180, 0, 0.1)', color: '#b45309', borderRadius: '8px', fontWeight: '700', display: 'flex', alignItems: 'center'}}>
                      <AlertTriangle size={20} style={{marginRight: '12px'}}/>
                      {predictionResult.warning}
                    </div>
                  )}
                  
                  <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
                    <div>
                      <h2 style={{fontSize: '1.8rem', marginBottom: '0.5rem', fontWeight: 800}}>
                        {predictionResult.prediction === 1 ? 'Yüksek Riskli Sepsis/Yatış Adayı' : 'Düşük Riskli (Taburcu Kontrollü)'}
                      </h2>
                      <p style={{fontSize:'1.1rem', opacity: 0.9}}>
                        Yapay Zeka, bu hastanın ileriki günlerde <b>{predictionResult.prediction === 1 ? 'yeniden hastanelik OLACAĞINI' : 'yeniden hastanelik olmayacağını'}</b> öngörüyor.
                      </p>
                    </div>
                    <div style={{textAlign: 'right', backgroundColor: 'rgba(255,255,255,0.7)', padding: '1rem 1.5rem', borderRadius: '12px'}}>
                      <div style={{fontSize: '3rem', fontWeight: '800', lineHeight: 1}}>
                        %{(predictionResult.risk_probability * 100).toFixed(1)}
                      </div>
                      <div style={{fontSize: '0.9rem', fontWeight: 700, textTransform: 'uppercase', marginTop: '0.5rem'}}>AI Kesinlik Puanı</div>
                    </div>
                  </div>
                  
                  {/* SHAP EXPLAINABLE AI BARS */}
                  {predictionResult.top_factors && predictionResult.top_factors.length > 0 && (
                    <div className="shap-bars">
                      <h4 style={{marginBottom: '1.5rem', fontSize: '1.1rem'}}>🧠 Etki Analizi (Neden Bu Karar Verildi?)</h4>
                      {predictionResult.top_factors.map((factor, idx) => {
                        const maxAbs = Math.max(...predictionResult.top_factors.map(f => Math.abs(f.impact)));
                        const widthPct = (Math.abs(factor.impact) / maxAbs) * 100;
                        const isPositive = factor.impact > 0;
                        
                        return (
                          <div key={idx} className="shap-item">
                            <div className="shap-label">
                              <span>{factor.factor}</span>
                              <span style={{color: isPositive ? '#b91c1c' : '#15803d', fontWeight: 800}}>
                                {isPositive ? 'Riski Artırdı' : 'Güveni Sağladı'} ({Math.abs(factor.impact)})
                              </span>
                            </div>
                            <div className="shap-bar-bg">
                              <div 
                                className="shap-bar-fill" 
                                style={{
                                  width: `${widthPct}%`, 
                                  backgroundColor: isPositive ? '#ef4444' : '#22c55e'
                                }}
                              ></div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: HASTALAR (PATIENTS) */}
        {activeTab === 'patients' && (
          <div>
            <div className="header">
              <h1>Geçmiş Hasta Analiz Kayıtları</h1>
              <p>Bu oturumda hekimler tarafından gerçekleştirilmiş Risk-AI tarama geçmişi.</p>
            </div>
            
            <div style={{backgroundColor: 'var(--surface)', borderRadius: '16px', border: '1px solid var(--border)', overflow: 'hidden', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.05)'}}>
              <table>
                <thead>
                  <tr>
                    <th>Ana Teşhis Sınıfı</th>
                    <th>Yaş Aralığı</th>
                    <th>Yatış Süresi</th>
                    <th>İlaç / İşlem</th>
                    <th>AI Güven Puanı</th>
                    <th>Nihai Karar</th>
                  </tr>
                </thead>
                <tbody>
                  {patientsList.length === 0 ? (
                    <tr>
                      <td colSpan="6" style={{textAlign: 'center', padding: '4rem 2rem', color: 'var(--text-light)', fontSize: '1.1rem'}}>
                        Henüz hiç hasta analizi gerçekleştirilmedi.<br/>Lütfen hesaplamalar sekmesinden veri girişi yapınız.
                      </td>
                    </tr>
                  ) : (
                    patientsList.map((p, idx) => (
                      <tr key={idx}>
                        <td style={{fontWeight: 600}}>{p.diag_1}</td>
                        <td>[{p.age}0-{p.age}9)</td>
                        <td>{p.time_in_hospital} Gün</td>
                        <td>{p.num_medications} / {p.num_procedures}</td>
                        <td style={{fontWeight: 700}}>%{(p.prob * 100).toFixed(1)}</td>
                        <td>
                          <span style={{
                            padding: '6px 12px', 
                            borderRadius: '100px', 
                            fontSize: '0.85rem', 
                            fontWeight: '700',
                            backgroundColor: p.risk === 'Yüksek' ? '#fef2f2' : '#f0fdf4',
                            color: p.risk === 'Yüksek' ? '#b91c1c' : '#15803d',
                            border: `1px solid ${p.risk === 'Yüksek' ? '#fca5a5' : '#86efac'}`
                          }}>
                            {p.risk} Risk Sınıfı
                          </span>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
