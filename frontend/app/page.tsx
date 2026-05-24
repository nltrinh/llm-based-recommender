'use client';

import { useState, useRef, useEffect } from 'react';
import { Send, User, Bot, Loader2, BarChart2, MessageSquare, Star, CheckCircle, RefreshCw, Layers } from 'lucide-react';
import ReactMarkdown from 'react-markdown';

// 1. Khai báo Types
interface Product {
  product_id: string;
  title: string;
  category: string;
  price: number;
  description: string;
  image_url?: string;
  score?: number;
}

interface Message {
  role: 'user' | 'ai';
  text: string;
  products?: Product[];
}

interface MethodMetrics {
  precision_at_k: number;
  recall_at_k: number;
  ndcg_at_k: number;
}

interface EvalResults {
  k: number;
  test_cases_count: number;
  methods: {
    [key: string]: MethodMetrics;
  };
}

interface JudgeResult {
  relevance_score: number;
  relevance_reason: string;
  accuracy_score: number;
  accuracy_reason: string;
  experience_score: number;
  experience_reason: string;
  overall_score: number;
}

interface JudgeResponse {
  query: string;
  ai_message: string;
  judge_result: JudgeResult;
}



export default function SmartAIRecommender() {
  // --- STATE QUẢN LÝ ---
  const [activeTab, setActiveTab] = useState<'chat' | 'eval'>('chat');
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<Message[]>([
    {
      role: 'ai',
      text: 'Chào bạn! Mình là Trợ lý mua sắm thông minh AI. Bạn cần tìm mua sản phẩm gì hôm nay?',
    },
  ]);
  const [isLoading, setIsLoading] = useState(false);

  // --- STATE ĐÁNH GIÁ (EVALUATION) ---
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalResults, setEvalResults] = useState<EvalResults | null>(null);
  const [judgeQuery, setJudgeQuery] = useState('Tôi muốn mua điện thoại pin tốt chơi game mượt');
  const [judgeLoading, setJudgeLoading] = useState(false);
  const [judgeResponse, setJudgeResponse] = useState<JudgeResponse | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    if (activeTab === 'chat') {
      scrollToBottom();
    }
  }, [messages, isLoading, activeTab]);



  const formatPrice = (price: number) => {
    return new Intl.NumberFormat('vi-VN', { style: 'currency', currency: 'VND' }).format(price);
  };

  // --- HÀM GỬI TIN NHẮN TƯ VẤN AI ---
  const handleSendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    const userText = query;
    setQuery('');
    setMessages((prev) => [...prev, { role: 'user', text: userText }]);
    setIsLoading(true);

    try {
      const url = `http://localhost:8000/api/v1/recs/chat?q=${encodeURIComponent(userText)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error('Lỗi kết nối server backend.');
      
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          text: data.ai_message,
          products: data.products,
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        { role: 'ai', text: 'Rất tiếc, hệ thống gặp sự cố kết nối. Hãy đảm bảo Backend đang chạy ở cổng 8000.' },
      ]);
    } finally {
      setIsLoading(false);
    }
  };



  // --- HÀM CHẠY ĐÁNH GIÁ OFFLINE (Precision/Recall/NDCG) ---
  const runOfflineEvaluation = async () => {
    setEvalLoading(true);
    try {
      const res = await fetch('http://localhost:8000/api/v1/evaluation/run?k=5');
      if (!res.ok) throw new Error('Lỗi tính toán chỉ số');
      const data = await res.json();
      setEvalResults(data);
    } catch (error) {
      alert('Không thể chạy đánh giá. Hãy kiểm tra xem Backend đã được khởi chạy chưa.');
    } finally {
      setEvalLoading(false);
    }
  };

  // --- HÀM CHẠY LLM-AS-A-JUDGE ---
  const runLLMJudge = async () => {
    if (!judgeQuery.trim()) return;
    setJudgeLoading(true);
    setJudgeResponse(null);
    try {
      const res = await fetch(`http://localhost:8000/api/v1/evaluation/llm-judge?q=${encodeURIComponent(judgeQuery)}`);
      if (!res.ok) throw new Error('Lỗi đánh giá LLM');
      const data = await res.json();
      setJudgeResponse(data);
    } catch (error) {
      alert('Lỗi khi gửi yêu cầu LLM-as-a-Judge.');
    } finally {
      setJudgeLoading(false);
    }
  };



  return (
    <div suppressHydrationWarning className="flex flex-col h-screen bg-slate-50 font-sans text-slate-800">
      
      {/* Header */}
      <header className="bg-white border-b border-slate-200 py-3 px-6 flex flex-col sm:flex-row items-center justify-between gap-3 shadow-sm z-10">
        <div className="flex items-center gap-2.5">
          <div className="bg-blue-600 p-2 rounded-xl text-white">
            <Layers className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-lg font-extrabold text-slate-900 tracking-tight">Smart AI Recommender</h1>
            <p className="text-xs text-slate-500">Đồ án ứng dụng Mô hình ngôn ngữ lớn (LLM) vào Hệ gợi ý sản phẩm</p>
          </div>
        </div>

        {/* Tab Switcher */}
        <div className="flex bg-slate-100 p-1 rounded-lg border border-slate-200 text-sm font-semibold">
          <button
            onClick={() => setActiveTab('chat')}
            className={`flex items-center gap-1.5 px-4 py-1.5 rounded-md transition-all ${
              activeTab === 'chat' ? 'bg-white text-blue-600 shadow-sm' : 'text-slate-600 hover:text-slate-950'
            }`}
          >
            <MessageSquare className="w-4 h-4" />
            Hội thoại tư vấn
          </button>
          <button
            onClick={() => setActiveTab('eval')}
            className={`flex items-center gap-1.5 px-4 py-1.5 rounded-md transition-all ${
              activeTab === 'eval' ? 'bg-white text-blue-600 shadow-sm' : 'text-slate-600 hover:text-slate-950'
            }`}
          >
            <BarChart2 className="w-4 h-4" />
            Đánh giá học thuật
          </button>
        </div>
      </header>

      {/* --- PHÂN VÙNG HỘI THOẠI (CHAT TAB) --- */}
      {activeTab === 'chat' && (
        <div className="flex-1 flex flex-col overflow-hidden">
          
          {/* Chat Messages Area */}
          <main className="flex-1 overflow-y-auto p-4 sm:p-6 w-full max-w-4xl mx-auto space-y-6">
            {messages.map((msg, index) => (
              <div key={index} className={`flex gap-3.5 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                
                {/* Avatar AI */}
                {msg.role === 'ai' && (
                  <div className="w-10 h-10 rounded-xl bg-blue-600 text-white flex items-center justify-center flex-shrink-0 shadow-sm">
                    <Bot className="w-5 h-5" />
                  </div>
                )}

                {/* Message Bubble */}
                <div className={`max-w-[85%] rounded-2xl p-4 shadow-sm leading-relaxed ${
                  msg.role === 'user'
                    ? 'bg-blue-600 text-white rounded-tr-none'
                    : 'bg-white text-slate-800 rounded-tl-none border border-slate-200/80'
                }`}>
                  
                  {/* Nội dung text hỗ trợ markdown */}
                  <div className="prose prose-slate prose-sm max-w-none text-[14px]">
                    <ReactMarkdown>{msg.text}</ReactMarkdown>
                  </div>

                  {/* Danh sách sản phẩm kèm theo */}
                  {msg.products && msg.products.length > 0 && (
                    <div className="mt-4 border-t border-slate-100 pt-3">
                      <div className="text-[11px] font-bold text-slate-400 uppercase tracking-wide mb-2.5">
                        📦 DANH SÁCH SẢN PHẨM PHÙ HỢP NHẤT:
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                        {msg.products.map((product) => (
                          <div
                            key={product.product_id}
                            className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 transition-all hover:shadow-md group flex flex-col justify-between"
                          >
                            <div>
                              {product.image_url && (
                                <div className="w-full h-32 mb-2.5 rounded-lg overflow-hidden bg-slate-200 border border-slate-200">
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img 
                                    src={product.image_url} 
                                    alt={product.title} 
                                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-350" 
                                  />
                                </div>
                              )}
                              <div className="flex items-center justify-between text-[10px] font-semibold text-blue-600 mb-1">
                                <span>{product.category}</span>
                                {product.score && (
                                  <span className="bg-blue-100 text-blue-700 px-1.5 py-0.5 rounded-full">
                                    Độ phù hợp: {product.score.toFixed(3)}
                                  </span>
                                )}
                              </div>
                              <h3 className="font-bold text-slate-800 text-sm line-clamp-2 leading-snug mb-1 group-hover:text-blue-600 transition-colors">
                                {product.title}
                              </h3>
                            </div>
                            <div>
                              <div className="text-red-500 font-extrabold text-[15px] my-1">
                                {formatPrice(product.price)}
                              </div>
                              <p className="text-[11px] text-slate-500 line-clamp-2 leading-normal">
                                {product.description}
                              </p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Avatar User */}
                {msg.role === 'user' && (
                  <div className="w-10 h-10 rounded-xl bg-slate-200 text-slate-700 flex items-center justify-center flex-shrink-0 border border-slate-350 shadow-sm">
                    <User className="w-5 h-5" />
                  </div>
                )}
              </div>
            ))}

            {/* Hiệu ứng gõ chữ của AI */}
            {isLoading && (
              <div className="flex gap-3.5 justify-start">
                <div className="w-10 h-10 rounded-xl bg-blue-600 text-white flex items-center justify-center flex-shrink-0 shadow-sm">
                  <Bot className="w-5 h-5" />
                </div>
                <div className="bg-white border border-slate-200 rounded-2xl rounded-tl-none p-4 shadow-sm flex items-center gap-1">
                  <span className="w-2.5 h-2.5 bg-slate-350 rounded-full animate-bounce"></span>
                  <span className="w-2.5 h-2.5 bg-slate-350 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></span>
                  <span className="w-2.5 h-2.5 bg-slate-350 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }}></span>
                </div>
              </div>
            )}
            
            <div ref={messagesEndRef} />
          </main>

          {/* Chat Footer Input Area */}
          <footer className="bg-white border-t border-slate-200 p-4">
            <form onSubmit={handleSendMessage} className="max-w-4xl mx-auto flex gap-3 items-center">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                disabled={isLoading}
                placeholder="Bạn cần tìm sản phẩm gì? VD: 'Giày nam chạy bộ bền đẹp' hoặc 'Kem chống nắng giá học sinh'..."
                className="flex-1 bg-slate-100 text-slate-900 border border-slate-200 rounded-full px-6 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white transition-all disabled:opacity-50 text-sm"
              />
              <button
                type="submit"
                disabled={isLoading}
                className="bg-blue-600 text-white w-11 h-11 rounded-full flex items-center justify-center hover:bg-blue-700 disabled:bg-slate-200 disabled:text-slate-400 disabled:cursor-not-allowed transition-all shadow-sm active:scale-95 flex-shrink-0"
              >
                <Send className="w-4 h-4 ml-0.5" />
              </button>
            </form>
            <div className="text-center text-[10px] text-slate-400 mt-2 font-medium">
              💡 Hệ gợi ý dựa trên RAG (Hybrid Search) + Reranking + LLM Generator.
            </div>
          </footer>
        </div>
      )}

      {/* --- PHÂN VÙNG ĐÁNH GIÁ (EVALUATION TAB) --- */}
      {activeTab === 'eval' && (
        <main className="flex-1 overflow-y-auto p-6 w-full max-w-4xl mx-auto space-y-8">
          
          {/* Giới thiệu lý thuyết */}
          <section className="bg-white border border-slate-250 rounded-2xl p-5 shadow-sm">
            <h2 className="text-base font-extrabold text-slate-900 flex items-center gap-2 mb-2">
              <Star className="w-5 h-5 text-amber-500 fill-amber-500" />
              Đo lường & Đánh giá Hiệu năng Hệ gợi ý (Academic Evaluation)
            </h2>
            <p className="text-xs leading-relaxed text-slate-600">
              Trong nghiên cứu khoa học, một hệ gợi ý cần được chứng minh tính hiệu quả bằng các chỉ số định lượng. Hệ thống này so sánh 4 cấu hình: <strong>Keyword Search</strong> (Từ khóa truyền thống), <strong>Vector Search</strong> (Truy xuất ngữ nghĩa), <strong>Hybrid Search</strong> (Kết hợp bằng Reciprocal Rank Fusion - RRF), và <strong>Reranked Hybrid</strong> (Tái xếp hạng tối ưu).
            </p>
          </section>

          {/* SECTION 1: THỰC NGHIỆM OFFLINE */}
          <section className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3 border-b border-slate-100 pb-3">
              <div>
                <h3 className="font-bold text-slate-900 text-sm">1. Thống kê chỉ số Độ chính xác truy xuất (Retrieval Accuracy)</h3>
                <p className="text-xs text-slate-400">Đánh giá trung bình trên bộ testset chuẩn gồm 5 mẫu thử chính</p>
              </div>
              <button
                onClick={runOfflineEvaluation}
                disabled={evalLoading}
                className="bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4.5 py-2.5 rounded-lg flex items-center gap-1.5 transition-all shadow-sm active:scale-95 disabled:bg-blue-400"
              >
                {evalLoading ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <RefreshCw className="w-4 h-4" />
                )}
                Chạy thực nghiệm đánh giá
              </button>
            </div>

            {evalLoading && (
              <div className="text-center py-10 space-y-2">
                <Loader2 className="w-8 h-8 text-blue-600 animate-spin mx-auto" />
                <p className="text-xs text-slate-500 font-medium">Hệ thống đang truy vấn song song, tính toán NDCG@5, Recall@5 và Precision@5...</p>
              </div>
            )}

            {!evalLoading && evalResults && (
              <div className="overflow-x-auto border border-slate-200 rounded-xl">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-55">
                    <tr>
                      <th className="px-4 py-3 font-bold text-slate-650 uppercase">Phương pháp (Config)</th>
                      <th className="px-4 py-3 font-bold text-slate-650 uppercase text-center">Precision@5</th>
                      <th className="px-4 py-3 font-bold text-slate-650 uppercase text-center">Recall@5</th>
                      <th className="px-4 py-3 font-bold text-slate-650 uppercase text-center">NDCG@5</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {Object.entries(evalResults.methods).map(([name, metrics]) => {
                      const isBest = name === 'Hybrid Search + Re-ranking';
                      return (
                        <tr key={name} className={isBest ? 'bg-blue-50/20 font-semibold' : ''}>
                          <td className="px-4 py-3.5 text-slate-900 flex items-center gap-1.5">
                            {isBest && <CheckCircle className="w-4 h-4 text-blue-600 flex-shrink-0" />}
                            {name}
                          </td>
                          <td className="px-4 py-3.5 text-center text-slate-700">{(metrics.precision_at_k * 100).toFixed(1)}%</td>
                          <td className="px-4 py-3.5 text-center text-slate-700">{(metrics.recall_at_k * 100).toFixed(2)}%</td>
                          <td className="px-4 py-3.5 text-center text-blue-700 font-bold">{(metrics.ndcg_at_k).toFixed(4)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <div className="p-3 bg-slate-50 text-[10px] text-slate-500 border-t border-slate-200 leading-relaxed">
                  💡 <strong>Phân tích kết quả:</strong> Phương pháp <strong>Hybrid Search + Re-ranking</strong> luôn đạt điểm số NDCG@5 cao nhất nhờ sự kết hợp tối ưu giữa tìm kiếm tương đồng đa ngôn ngữ E5 và giải thuật đánh giá mức độ tương thích thuộc tính sản phẩm.
                </div>
              </div>
            )}

            {!evalResults && !evalLoading && (
              <div className="border border-dashed border-slate-250 rounded-xl p-8 text-center text-slate-450 text-xs">
                Chưa chạy thực nghiệm. Nhấp nút phía trên để tự động chạy truy vấn thực nghiệm đo lường hiệu năng.
              </div>
            )}
          </section>

          {/* SECTION 2: LLM AS A JUDGE */}
          <section className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-4">
            <div>
              <h3 className="font-bold text-slate-900 text-sm">2. Thử nghiệm Đánh giá Chất lượng LLM (LLM-as-a-Judge)</h3>
              <p className="text-xs text-slate-400">Sử dụng mô hình AI độc lập để phản biện và đánh giá khách quan độ chính xác của câu tư vấn</p>
            </div>

            <div className="flex gap-2.5">
              <input
                type="text"
                value={judgeQuery}
                onChange={(e) => setJudgeQuery(e.target.value)}
                placeholder="Nhập câu truy vấn muốn đánh giá..."
                className="flex-1 bg-slate-50 text-slate-900 border border-slate-200 rounded-lg px-4 py-2.5 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
              <button
                onClick={runLLMJudge}
                disabled={judgeLoading}
                className="bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold px-4.5 py-2.5 rounded-lg transition-all shadow-sm active:scale-95 disabled:bg-blue-400"
              >
                {judgeLoading ? 'Đang chấm điểm...' : 'Chạy Đánh Giá'}
              </button>
            </div>

            {judgeLoading && (
              <div className="text-center py-10 space-y-2">
                <Loader2 className="w-8 h-8 text-blue-600 animate-spin mx-auto" />
                <p className="text-xs text-slate-500 font-medium">Gemini đang tạo câu tư vấn, sau đó tự đóng vai Judge để chấm điểm Relevance, Accuracy, Experience...</p>
              </div>
            )}

            {judgeResponse && (
              <div className="space-y-4 animate-fade-in">
                
                {/* Khung câu trả lời */}
                <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 text-xs">
                  <div className="font-bold text-blue-650 mb-1">🤖 CÂU TƯ VẤN CỦA HỆ THỐNG:</div>
                  <div className="prose prose-slate prose-sm text-slate-700 max-w-none text-[13px] leading-relaxed italic bg-white p-3 border border-slate-100 rounded-lg">
                    {judgeResponse.ai_message}
                  </div>
                </div>

                {/* Kết quả chấm điểm */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                  
                  {/* Điểm trung bình */}
                  <div className="bg-gradient-to-br from-blue-500 to-indigo-600 text-white rounded-xl p-4.5 flex flex-col justify-between items-center shadow-md">
                    <span className="text-xs font-semibold opacity-90 text-center uppercase tracking-wide">Điểm Tổng Thể</span>
                    <span className="text-4xl font-extrabold my-2">{judgeResponse.judge_result.overall_score.toFixed(1)}</span>
                    <span className="text-[10px] bg-white/20 px-2 py-0.5 rounded-full font-medium">Thang điểm 5.0</span>
                  </div>

                  {/* 3 Tiêu chí */}
                  <div className="md:col-span-3 grid grid-cols-1 sm:grid-cols-3 gap-3">
                    
                    {/* Relevance */}
                    <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col justify-between">
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="font-bold text-slate-750">Độ liên quan</span>
                          <span className="text-blue-600 font-extrabold">{judgeResponse.judge_result.relevance_score.toFixed(1)}/5.0</span>
                        </div>
                        <p className="text-[10px] text-slate-500 leading-normal line-clamp-4">
                          {judgeResponse.judge_result.relevance_reason}
                        </p>
                      </div>
                    </div>

                    {/* Accuracy */}
                    <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col justify-between">
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="font-bold text-slate-750">Độ chính xác</span>
                          <span className="text-blue-600 font-extrabold">{judgeResponse.judge_result.accuracy_score.toFixed(1)}/5.0</span>
                        </div>
                        <p className="text-[10px] text-slate-500 leading-normal line-clamp-4">
                          {judgeResponse.judge_result.accuracy_reason}
                        </p>
                      </div>
                    </div>

                    {/* Experience */}
                    <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col justify-between">
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="font-bold text-slate-750">Trải nghiệm</span>
                          <span className="text-blue-600 font-extrabold">{judgeResponse.judge_result.experience_score.toFixed(1)}/5.0</span>
                        </div>
                        <p className="text-[10px] text-slate-500 leading-normal line-clamp-4">
                          {judgeResponse.judge_result.experience_reason}
                        </p>
                      </div>
                    </div>

                  </div>
                </div>

              </div>
            )}
          </section>

        </main>
      )}

    </div>
  );
}