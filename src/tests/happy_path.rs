#[test]
fn test_caminho_feliz_end_to_end() {
    use crate::cas::CasStore;
    use crate::elaborator::Elaborator;
    use crate::ir::IrBuilder;
    use crate::kernel::{Context, infer_with_cas, normalize_step_bounded_with_cas};
    use crate::lexer::Lexer;
    use crate::parser::Parser;
    use crate::term::{Multiplicity, Term};
    use std::collections::HashSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    
    let src = r#"
struct Config {
    base: Nat,
    habilitado: Bool,
}

enum Status {
    Ativo(valor: Nat),
    Inativo,
}

fn somar_um(x: Nat) -> Nat {
    repeat 1 from x with (i, acc) {
        acc
    }
}

fn somar(a: Nat, b: Nat) -> Nat {
    repeat a from b with (i, acc) {
        somar_um(acc)
    }
}

fn processar(cfg: Config, st: Status) -> Nat {
    match cfg.habilitado {
        case true: match st {
            case Ativo(v): somar(cfg.base, v)
            case Inativo(): cfg.base
        }
        case false: 0
    }
}

fn main_teste() -> Nat {
    let cfg = Config(2, true);
    let st = Ativo(3);
    processar(cfg, st)
}
"#;

    
    let mut lexer = Lexer::new(src);
    let tokens = lexer.tokenize().expect("falha na tokenização");
    let program = Parser::new(tokens)
        .parse_program()
        .expect("falha no parsing");

    assert_eq!(program.decls.len(), 6);

    
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let db_path = std::env::temp_dir()
        .join(format!("axolotl_happy_{nanos}.redb"))
        .to_string_lossy()
        .into_owned();

    let store = CasStore::open(&db_path).expect("falha ao abrir CasStore");
    let mut elaborator = Elaborator::new(&store);
    let elaborated = elaborator
        .elaborate_program(&program)
        .expect("falha na elaboração do programa");

    assert_eq!(elaborated.inductive_cids.len(), 2); 
    assert_eq!(elaborated.items.len(), 4); 

    
    let main_item = elaborated
        .items
        .iter()
        .find(|item| item.name == "main_teste")
        .expect("função main_teste não encontrada");

    let mut ctx = Context::new();
    let mut visited = HashSet::new();
    let inferred_ty = infer_with_cas(
        &mut ctx,
        &main_item.term,
        Multiplicity::Omega,
        Some(&store),
        &mut visited,
        0,
    )
    .expect("falha na inferência de tipo do kernel");

    assert_eq!(inferred_ty, Term::NatTy);

    let normal_form = normalize_step_bounded_with_cas(&main_item.term, 10_000, Some(&store))
        .expect("falha na normalização NbE");

    
    assert_eq!(
        normal_form,
        Term::NatSucc(Box::new(Term::NatSucc(Box::new(Term::NatZero))))
    );

    
    let mut ir_builder = IrBuilder::new();
    let ir = ir_builder
        .lower_term(&main_item.term)
        .expect("falha no lowering para ProgramIr");

    assert!(ir.main_locals > 0);

    
    let _ = std::fs::remove_file(db_path);
}
