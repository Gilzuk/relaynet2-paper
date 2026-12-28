// CV32E40P without floating-point unit (RV32IMC), 4 MB code and 4 MB data memory. IWAIT: extra cycles per instruction fetch, 0 = on-chip memory without wait states; data memory always without.
module tb #(parameter F=0)(input logic clk,input logic rst_n,output logic done,output logic [31:0] pc);
 logic [31:0] rom[0:1048575], ram[0:1048575]; int iwait=0, w=0; string f;
 logic ireq,irv,dreq,drv,dwe; logic [31:0] ia,ir,da,dw,dr; logic [3:0] be;
 initial begin if(!$value$plusargs("hex=%s",f)) $fatal(1,"no hex"); $readmemh(f,rom); void'($value$plusargs("iwait=%d",iwait)); done=0; end
 assign pc=ia; wire ign=ireq&&(w>=iwait);
 always_ff @(posedge clk) if(!rst_n) begin irv<=0; drv<=0; w<=0; end else begin
  w<=(ireq&&!ign)?w+1:0; irv<=ign; ir<=rom[ia[21:2]]; drv<=dreq; dr<=da[31:28]==4'h8&&!da[22]?rom[da[21:2]]:ram[da[21:2]];
  if(dreq&&dwe) begin if(da==32'h10000000) $write("%c",dw[7:0]); else if(da==32'h10000004) done<=1; else for(int i=0;i<4;i++) if(be[i]) ram[da[21:2]][8*i+:8]<=dw[8*i+:8]; end end
 cv32e40p_top #(.FPU(F)) u(.clk_i(clk),.rst_ni(rst_n),.pulp_clock_en_i(1'b1),.scan_cg_en_i(1'b0),.boot_addr_i(32'h80000000),.mtvec_addr_i(32'h80000000),.dm_halt_addr_i(0),.hart_id_i(0),.dm_exception_addr_i(0),
  .instr_req_o(ireq),.instr_gnt_i(ign),.instr_rvalid_i(irv),.instr_addr_o(ia),.instr_rdata_i(ir),.data_req_o(dreq),.data_gnt_i(1'b1),.data_rvalid_i(drv),.data_we_o(dwe),.data_be_o(be),.data_addr_o(da),.data_wdata_o(dw),.data_rdata_i(dr),
  .irq_i(0),.irq_ack_o(),.irq_id_o(),.debug_req_i(1'b0),.debug_havereset_o(),.debug_running_o(),.debug_halted_o(),.fetch_enable_i(1'b1),.core_sleep_o());
endmodule
